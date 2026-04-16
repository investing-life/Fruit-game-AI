"""
학습 스크립트 (Training Script)
PPO 에이전트를 실제 디바이스 환경에서 학습.
"""
import argparse
import os
import sys

# 프로젝트 루트를 PYTHONPATH에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import CONFIG
from env.fruit_env import FruitBlastEnv
from agent.ppo_agent import FruitPPOAgent


def parse_args():
    parser = argparse.ArgumentParser(description="후르츠 블라스트 PPO 학습")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="총 학습 타임스텝 (기본: config 설정값)")
    parser.add_argument("--resume", type=str, default=None,
                        help="이전 모델 경로 (이어서 학습)")
    parser.add_argument("--device-serial", type=str, default=None,
                        help="ADB 디바이스 시리얼")
    parser.add_argument("--yolo-model", type=str, default=None,
                        help="YOLO 모델 경로")
    parser.add_argument("--render", action="store_true",
                        help="학습 중 화면 렌더링")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  후르츠 블라스트 DRL Agent - 학습 모드")
    print("=" * 60)

    # 환경 생성
    render_mode = "human" if args.render else None
    env = FruitBlastEnv(
        render_mode=render_mode,
        device_serial=args.device_serial,
        yolo_model_path=args.yolo_model,
    )

    # 에이전트 생성 (이전 모델이 있으면 로드)
    agent = FruitPPOAgent(env=env, load_path=args.resume)

    # 학습 실행
    try:
        agent.train(total_timesteps=args.timesteps)
    except KeyboardInterrupt:
        print("\n[Train] 사용자 중단. 현재 모델 저장 중...")
        agent.save(os.path.join(CONFIG.train.save_dir, "ppo_fruit_interrupted"))
        print("[Train] 저장 완료.")
    finally:
        env.close()

    print("[Train] 학습 종료.")


if __name__ == "__main__":
    main()
