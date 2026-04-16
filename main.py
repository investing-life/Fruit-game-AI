"""
후르츠 블라스트 SAC Agent - 메인 파이프라인
============================================
전체 시스템을 통합하여 실행하는 진입점.

파이프라인 흐름:
    1. 디바이스 연결 확인
    2. YOLO 모델 로드
    3. 게임 환경 초기화
    4. 모드에 따라 학습(train) 또는 추론(play) 실행

    [학습 루프]
    env.reset() → 게임 재시작
      ↓
    screen.capture() → YOLO.detect() → classify() → obs 벡터
      ↓
    SAC.predict(obs) → action_x (0.0 ~ 1.0)
      ↓
    controller.drop_fruit(action_x) → ADB tap
      ↓
    screen.wait_until_stable()
      ↓
    reward = score_delta  (game over 시 -100 추가)
      ↓
    replay_buffer.add(transition)  ← 버리지 않고 보관
      ↓
    SAC.train(batch from buffer)   ← 매 스텝 학습
      ↓
    반복 (game over or max_steps까지)
"""
import argparse
import os
import sys
import time
import warnings

# MPS 환경에서 pin_memory 미지원 경고 억제
warnings.filterwarnings("ignore", message=".*pin_memory.*not supported on MPS.*")

import numpy as np

from config.settings import CONFIG
from controller.adb_controller import ADBController
from env.fruit_env import FruitBlastEnv
from agent.sac_agent import FruitSACAgent


def parse_args():
    parser = argparse.ArgumentParser(
        description="후르츠 블라스트 SAC Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 학습 모드 (대시보드 포함)
  python main.py --mode train --timesteps 500000

  # 학습 이어하기
  python main.py --mode train --resume models/sac_fruit/sac_fruit_final

  # 플레이 모드 (학습된 모델로 자동 플레이)
  python main.py --mode play --model models/sac_fruit/best/best_model

  # 디버그 모드 (화면 캡처 + 인식 상태 실시간 확인)
  python main.py --mode debug
        """,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "play", "debug"],
        default="train",
        help="실행 모드: train(학습), play(자동 플레이), debug(디버깅)",
    )
    parser.add_argument("--model", type=str, default=None,
                        help="학습된 모델 경로 (play 모드용)")
    parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None,
                        help="이어서 학습할 모델 경로 (생략 시 최신 체크포인트 자동 탐색)")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="학습 타임스텝 수")
    parser.add_argument("--episodes", type=int, default=10,
                        help="플레이 에피소드 수")
    parser.add_argument("--device-serial", type=str, default=None,
                        help="ADB 디바이스 시리얼")
    parser.add_argument("--yolo-model", type=str, default=None,
                        help="YOLO 모델 경로")
    parser.add_argument("--render", action="store_true",
                        help="화면 렌더링 활성화")
    return parser.parse_args()


# ═══════════════════════════════════════════════════
#  모드별 실행 함수
# ═══════════════════════════════════════════════════

def _find_latest_model(save_dir: str):
    """save_dir에서 가장 최근 모델 파일 경로 반환 (확장자 없이). 없으면 None.
    우선순위: final > interrupted > *_steps (스텝 수 내림차순)
    """
    import glob as _glob
    import re

    final = os.path.join(save_dir, "sac_fruit_final.zip")
    if os.path.exists(final):
        return os.path.join(save_dir, "sac_fruit_final")

    interrupted = os.path.join(save_dir, "sac_fruit_interrupted.zip")
    if os.path.exists(interrupted):
        return os.path.join(save_dir, "sac_fruit_interrupted")

    # 스텝 수 기준 내림차순 정렬 (파일명에서 숫자 파싱)
    checkpoints = _glob.glob(os.path.join(save_dir, "sac_fruit_*_steps.zip"))
    if checkpoints:
        def _step_num(path):
            m = re.search(r"_(\d+)_steps\.zip$", path)
            return int(m.group(1)) if m else 0
        return max(checkpoints, key=_step_num)[:-4]

    return None


def _confirm_reset(cfg):
    """
    --resume 없이 train 실행 시 초기화 여부 확인.
    y: save_dir 전체 + 로그 파일 삭제 후 새로 시작 → None 반환
    그 외: 기존 데이터 유지, --resume과 동일하게 처리 → load_path 반환
    """
    import glob as _glob

    log_targets = [
        "logs/tensorboard/episode_history.json",
        "logs/tensorboard/training_state.json",
    ]
    model_files = [
        f for f in _glob.glob(os.path.join(cfg.save_dir, "**", "*"), recursive=True)
        if os.path.isfile(f)
    ]
    existing_logs = [p for p in log_targets if os.path.exists(p)]
    existing = existing_logs + model_files

    if not existing:
        return None  # 지울 파일 없으면 새로 시작

    print("\n기존 학습 데이터가 있습니다:")
    for p in [os.path.join(cfg.save_dir, "replay_buffer.pkl"),
              os.path.join(cfg.save_dir, "sac_fruit_final.zip")] + log_targets:
        if os.path.exists(p):
            print(f"  {p}  ({os.path.getsize(p)/1024:.1f} KB)")
    print()

    ans = input("초기화하고 새로 시작하시겠습니까? [y/N] ").strip().lower()
    if ans == "y":
        for p in existing:
            os.remove(p)
            print(f"  삭제: {p}")
        print()
        return None  # 새로 시작
    else:
        load_path = _find_latest_model(cfg.save_dir)
        if load_path:
            print(f"[Agent] 기존 데이터 유지 → resume: {load_path}\n")
        return load_path


def run_train(args):
    """학습 모드: SAC 에이전트 학습 + Streamlit 대시보드 연동."""
    from monitor.dashboard import StateLoggerCallback

    cfg = CONFIG.train
    timesteps = args.timesteps or cfg.total_timesteps

    if args.resume == "auto":
        resume_path = _find_latest_model(cfg.save_dir)
        if resume_path:
            print(f"[Agent] --resume: 최신 모델 자동 선택 → {resume_path}\n")
        else:
            print("[Agent] --resume: 저장된 모델 없음 → 새로 시작\n")
    elif args.resume:
        resume_path = args.resume
    else:
        resume_path = _confirm_reset(cfg)

    print("\n📊 대시보드 실행 (별도 터미널에서):")
    print("   streamlit run monitor/app.py\n")

    env = FruitBlastEnv(
        render_mode="human" if args.render else None,
        device_serial=args.device_serial,
        yolo_model_path=args.yolo_model,
    )

    agent = FruitSACAgent(env=env, load_path=resume_path)

    logger_cb = StateLoggerCallback(
        log_dir=cfg.log_dir,
        total_timesteps=timesteps,
        resume=bool(resume_path),
    )

    try:
        agent.train(
            total_timesteps=timesteps,
            extra_callbacks=[logger_cb],
        )
    except KeyboardInterrupt:
        print("\n학습 중단. 모델 저장 중...")
        agent.save(os.path.join(cfg.save_dir, "sac_fruit_interrupted"))
    finally:
        env.close()


def run_play(args):
    """플레이 모드: 학습된 SAC 에이전트로 자동 플레이."""
    if not args.model:
        print("❌ --model 인자가 필요합니다.")
        sys.exit(1)

    print(f"\n플레이 모드 시작 (모델: {args.model})")

    env = FruitBlastEnv(
        render_mode="human",
        device_serial=args.device_serial,
        yolo_model_path=args.yolo_model,
    )

    agent = FruitSACAgent(env=env, load_path=args.model)
    all_scores = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        ep_score = 0.0
        step = 0
        done = False

        print(f"\n{'─' * 40}")
        print(f"  에피소드 {ep + 1} / {args.episodes}")
        print(f"{'─' * 40}")

        while not done:
            action_x = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(
                np.array([action_x], dtype=np.float32)
            )
            ep_score += reward
            step += 1
            done = terminated or truncated

            if step % 10 == 0:
                game_score = info.get("game_score", 0)
                print(
                    f"  Step {step:4d} | "
                    f"X: {action_x:.3f} | "
                    f"Score: {game_score} | "
                    f"Barrel: {info.get('num_barrel_fruits', '?')}"
                )

            env.render()

        final = info.get("final_score") or info.get("game_score", 0)
        all_scores.append(final)
        print(f"\n  에피소드 결과: 게임 점수={final}, 스텝={step}")

    print(f"\n{'═' * 50}")
    print(f"  전체 결과 ({args.episodes} 에피소드)")
    print(f"  평균 점수: {np.mean(all_scores):.0f}")
    print(f"  최고 점수: {np.max(all_scores):.0f}")
    print(f"  최저 점수: {np.min(all_scores):.0f}")
    print(f"{'═' * 50}")

    env.close()


def run_debug(args):
    """디버그 모드: 화면 캡처 + YOLO 인식 + 점수 OCR 실시간 확인."""
    import cv2
    from vision.capture import ScreenCapture
    from vision.detector import FruitDetector
    from vision.state_parser import StateParser
    from vision.score_reader import ScoreReader
    import signal

    print("\n디버그 모드 시작")
    print("  키보드 조작: 'q' 또는 ESC=종료, 'a'=랜덤 액션")

    screen = ScreenCapture(serial=args.device_serial)
    detector = FruitDetector(model_path=args.yolo_model)
    parser = StateParser()
    score_reader = ScoreReader()
    controller = ADBController(serial=args.device_serial)

    if controller.check_device_connected():
        print("  ✅ 디바이스 연결됨")
        resolution = controller.get_screen_resolution()
        print(f"  📱 해상도: {resolution[0]}x{resolution[1]}")
    else:
        print("  ❌ 디바이스 미연결! ADB 연결을 확인하세요.")
        return

    running = True

    def _handle_sigint(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_sigint)

    def _draw_overlays(img, score):
        """캡처 ROI, 분류 기준선, 점수를 프레임에 직접 그린다."""
        h, w = img.shape[:2]

        def px(xn, yn):
            return int(xn * w), int(yn * h)

        def rect(x1n, y1n, x2n, y2n, color, label=""):
            p1, p2 = px(x1n, y1n), px(x2n, y2n)
            cv2.rectangle(img, p1, p2, color, 2)
            if label:
                cv2.putText(img, label, (p1[0] + 4, p1[1] + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        def hline(yn, color, label=""):
            y = int(yn * h)
            cv2.line(img, (0, y), (w, y), color, 1, cv2.LINE_AA)
            if label:
                cv2.putText(img, label, (4, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        def vline(xn, color, label=""):
            x = int(xn * w)
            cv2.line(img, (x, 0), (x, h), color, 1, cv2.LINE_AA)
            if label:
                cv2.putText(img, label, (x + 4, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # ── OCR 캡처 영역 ────────────────────────────────────────
        # 인게임 점수 ROI (노란 박스)
        rect(score_reader.INGAME_ROI_X1, score_reader.INGAME_ROI_Y1,
             score_reader.INGAME_ROI_X2, score_reader.INGAME_ROI_Y2,
             (0, 220, 220), "Score ROI")

        # 게임오버 점수 ROI (주황 박스) + OCR 결과
        rect(score_reader.GAMEOVER_ROI_X1, score_reader.GAMEOVER_ROI_Y1,
             score_reader.GAMEOVER_ROI_X2, score_reader.GAMEOVER_ROI_Y2,
             (0, 140, 255), "GameOver Score ROI")
        go_score = score_reader.read_gameover_score(img)
        go_text = str(go_score) if go_score else "?"
        go_x = int(score_reader.GAMEOVER_ROI_X1 * w)
        go_y = int(score_reader.GAMEOVER_ROI_Y2 * h) + 18
        cv2.putText(img, f"GO-OCR: {go_text}", (go_x, go_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"GO-OCR: {go_text}", (go_x, go_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2, cv2.LINE_AA)

        # ── 인식된 점수 (크게 표시) ──────────────────────────────
        score_text = str(score) if score is not None else "?"
        score_color = (0, 255, 128) if score is not None else (0, 80, 255)
        roi_cx = int((score_reader.INGAME_ROI_X1 + score_reader.INGAME_ROI_X2) / 2 * w)
        roi_y2 = int(score_reader.INGAME_ROI_Y2 * h)
        # 테두리 (검정) + 본문 (컬러)
        cv2.putText(img, f"OCR: {score_text}", (roi_cx - 50, roi_y2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"OCR: {score_text}", (roi_cx - 50, roi_y2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, score_color, 2, cv2.LINE_AA)

        # ── 과일 분류 기준선 ─────────────────────────────────────
        # 통 상단 경계 (파란 수평선)
        hline(parser.BARREL_TOP_Y, (255, 100, 0), f"barrel top y={parser.BARREL_TOP_Y}")

        # 게임오버 라인 (빨간 수평선)
        hline(CONFIG.device.gameover_line_y, (0, 0, 220),
              f"gameover y={CONFIG.device.gameover_line_y}")

        # current / next 구분선 (초록 수직선)
        vline(parser.NEXT_FRUIT_X, (0, 200, 80),
              f"next_fruit x={parser.NEXT_FRUIT_X}")

        # ── 드롭 가능 범위 ───────────────────────────────────────
        cfg_d = CONFIG.device
        # 드롭 X 범위 양쪽 경계선 (흰 점선 느낌으로 얇게)
        vline(cfg_d.drop_x_min, (200, 200, 200), f"drop_x_min={cfg_d.drop_x_min}")
        vline(cfg_d.drop_x_max, (200, 200, 200), f"drop_x_max={cfg_d.drop_x_max}")
        # 드롭 Y 범위 박스 (흰 박스, 실제 탭이 발생하는 좁은 띠)
        rect(cfg_d.drop_x_min, cfg_d.drop_y_min,
             cfg_d.drop_x_max, cfg_d.drop_y_max,
             (220, 220, 220), "drop zone")

        return img

    while running:
        frame = screen.capture()
        annotated, detections = detector.detect_with_visualization(frame)

        obs, state = parser.parse_from_detections(detections)
        current_name = state.current_fruit.class_name if state.current_fruit else "none"
        next_name    = state.next_fruit.class_name    if state.next_fruit    else "none"

        score = score_reader.read_ingame_score(frame)

        # 오버레이 그리기
        _draw_overlays(annotated, score)

        print(f"\n  Current: {current_name} | Next: {next_name} | Score(OCR): {score}")
        print(f"  Fruits in barrel: {len(state.barrel_fruits)}")
        for i, det in enumerate(state.barrel_fruits):
            print(
                f"    [{i}] {det.class_name:10s} | "
                f"pos: ({det.x_center:.3f}, {det.y_center:.3f}) | "
                f"r: {det.radius:.3f} | "
                f"conf: {det.confidence:.3f}"
            )
        print(f"  Obs shape: {obs.shape}, range: [{obs.min():.3f}, {obs.max():.3f}]")

        cv2.imshow("Debug - Fruit Detection", annotated)
        key = cv2.waitKey(500) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("a"):
            action = np.random.uniform(0.2, 0.8)
            print(f"  Random action: X={action:.3f}")
            controller.drop_fruit(action)
            time.sleep(CONFIG.device.action_delay_sec)

    cv2.destroyAllWindows()
    print("  Debug mode exit")


# ═══════════════════════════════════════════════════
#  메인
# ═══════════════════════════════════════════════════

def main():
    args = parse_args()

    print("╔══════════════════════════════════════════════╗")
    print("║   🍉 후르츠 블라스트 SAC Agent v2.0         ║")
    print("║   YOLO + SAC (off-policy) + ADB Pipeline    ║")
    print("╚══════════════════════════════════════════════╝")

    if args.mode != "debug":
        controller = ADBController(serial=args.device_serial)
        if not controller.check_device_connected():
            print("\n❌ ADB 디바이스가 연결되지 않았습니다.")
            print("   1. USB 디버깅이 활성화되어 있는지 확인")
            print("   2. 'adb devices'로 디바이스 확인")
            print("   3. --device-serial 옵션 확인")
            sys.exit(1)

        resolution = controller.get_screen_resolution()
        print(f"\n📱 디바이스 연결됨: {resolution[0]}x{resolution[1]}")

    if args.mode == "train":
        run_train(args)
    elif args.mode == "play":
        run_play(args)
    elif args.mode == "debug":
        run_debug(args)


if __name__ == "__main__":
    main()
