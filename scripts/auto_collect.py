"""
자동 게임 플레이 + 데이터 수집 스크립트
게임을 자동으로 플레이하면서 스크린샷을 수집합니다.
게임오버 감지 시 앱을 자동으로 재시작합니다.

사용법:
    python scripts/auto_collect.py --output data/auto_collected
    (Ctrl+C로 중단)
"""
import argparse
import os
import select
import sys
import time
import random
import subprocess
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.capture import ScreenCapture
from config.settings import CONFIG

# 템플릿 경로
TMPL_GAMEOVER  = "data/auto_collected/tmpl_gameover.jpg"
TMPL_GAMEOVER2 = "data/auto_collected/tmpl_gameover2.jpg"
TMPL_GAMESTART = "data/auto_collected/tmpl_gamestart.jpg"

# 재시작 시퀀스 좌표 (1080x2340 기준)
NAV_Y         = 2270   # 하단 네비게이션 바 Y
NAV_LEFT_X    = 180    # ||| 최근 앱 버튼 X (20%)
NAV_MID_X     = 540    # ○ 홈 버튼 X (50%)
APP_ICON_X    = 327    # 후르츠 블라스트 아이콘 X
APP_ICON_Y    = 216    # 후르츠 블라스트 아이콘 Y
GAMESTART_X   = 540    # 게임시작 버튼 X
GAMESTART_Y   = 1790   # 게임시작 버튼 Y


def parse_args():
    parser = argparse.ArgumentParser(description="자동 게임 플레이 + 데이터 수집")
    parser.add_argument("--output", type=str, default="data/auto_collected",
                        help="스크린샷 저장 폴더")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="클릭 후 대기 시간 (초)")
    parser.add_argument("--device-serial", type=str, default=None,
                        help="ADB 디바이스 시리얼")
    parser.add_argument("--crop", action="store_true", default=True,
                        help="게임 영역만 크롭 (기본: True)")
    return parser.parse_args()


# ──────────────────────────────────────────────
#  ADB Persistent Shell
# ──────────────────────────────────────────────

class AdbShell:
    """
    ADB shell 세션을 하나 열어두고 재사용.
    매번 adb shell을 새로 여는 오버헤드(프로세스 생성 + USB 핸드셰이크)를 제거.
    """

    def __init__(self, serial: str = None):
        self._serial = serial
        self._proc = self._open()

    def _open(self):
        cmd = ["adb"]
        if self._serial:
            cmd += ["-s", self._serial]
        cmd += ["shell"]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _send(self, shell_cmd: str, timeout: float = 3.0) -> bool:
        """shell 명령 전송 후 __DONE__ 마커로 완료 확인."""
        try:
            line = f"{shell_cmd}; echo __DONE__\n"
            self._proc.stdin.write(line.encode())
            self._proc.stdin.flush()

            start = time.time()
            buf = b""
            while time.time() - start < timeout:
                ready, _, _ = select.select([self._proc.stdout], [], [], 0.1)
                if ready:
                    chunk = self._proc.stdout.read1(4096)
                    buf += chunk
                    if b"__DONE__" in buf:
                        return True
            print(f"⚠️ ADB shell timeout: {shell_cmd[:50]}")
            return False
        except (BrokenPipeError, OSError):
            print("⚠️ ADB shell 연결 끊김 → 재연결")
            self._proc = self._open()
            return False

    def tap(self, x: int, y: int) -> bool:
        return self._send(f"input tap {x} {y}")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
        return self._send(f"input swipe {x1} {y1} {x2} {y2} {duration_ms}", timeout=5.0)

    def close(self):
        try:
            self._proc.stdin.write(b"exit\n")
            self._proc.stdin.flush()
            self._proc.wait(timeout=2)
        except Exception:
            self._proc.kill()


# ──────────────────────────────────────────────
#  게임 상태 감지
# ──────────────────────────────────────────────

class GameStateDetector:
    """템플릿 매칭으로 게임오버 / 게임시작 화면 감지."""

    GAMEOVER_THRESH  = 0.75
    GAMESTART_THRESH = 0.75

    def __init__(self):
        self.tmpl_gameover = cv2.imread(TMPL_GAMEOVER)
        if self.tmpl_gameover is None:
            raise FileNotFoundError(f"템플릿 없음: {TMPL_GAMEOVER}")

        self.tmpl_gameover2 = cv2.imread(TMPL_GAMEOVER2)
        if self.tmpl_gameover2 is None:
            raise FileNotFoundError(f"템플릿 없음: {TMPL_GAMEOVER2}")

        gs_raw = cv2.imread(TMPL_GAMESTART)
        if gs_raw is None:
            raise FileNotFoundError(f"템플릿 없음: {TMPL_GAMESTART}")
        # game start.jpeg는 648px 너비 소스 → 1080px 스케일로 업스케일
        scale = 1080 / 648
        new_w = int(gs_raw.shape[1] * scale)
        new_h = int(gs_raw.shape[0] * scale)
        self.tmpl_gamestart = cv2.resize(gs_raw, (new_w, new_h))

    def is_game_over(self, frame: np.ndarray) -> bool:
        """프레임에서 게임오버 멜론 또는 Game Over 배너가 감지되면 True."""
        for tmpl in (self.tmpl_gameover, self.tmpl_gameover2):
            result = cv2.matchTemplate(frame, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            if max_val >= self.GAMEOVER_THRESH:
                return True
        return False

    def is_game_start(self, frame: np.ndarray) -> bool:
        """프레임에서 게임시작 버튼이 감지되면 True."""
        h, w = frame.shape[:2]
        th, tw = self.tmpl_gamestart.shape[:2]
        if th > h or tw > w:
            return False
        result = cv2.matchTemplate(frame, self.tmpl_gamestart, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return max_val >= self.GAMESTART_THRESH


# ──────────────────────────────────────────────
#  앱 재시작 시퀀스
# ──────────────────────────────────────────────

def restart_game(adb: AdbShell, capturer: ScreenCapture, detector: GameStateDetector):
    """
    게임오버 후 앱 재시작 시퀀스.
    1) 하단 스와이프 → 네비게이션 바 표시
    2) ||| 버튼 → 최근 앱 목록
    3) 오른쪽→왼쪽 드래그 (앱 카드 이동)
    4) 위로 드래그 → 앱 종료
    5) ○ 홈 버튼
    6) 후르츠 블라스트 아이콘 클릭
    7) 게임시작 버튼 클릭
    """
    print("\n  ──────────────────────────────")
    print("  [재시작] 게임오버 감지 → 앱 재시작")

    # 1. 하단에서 위로 스와이프 → 네비게이션 바 표시
    print("  [1/7] 하단 스와이프 → 네비바 표시")
    adb.swipe(540, 2310, 540, 2000, 200)
    time.sleep(0.8)

    # 2. ||| 최근 앱 버튼 클릭
    print("  [2/7] 최근 앱 버튼 클릭")
    adb.tap(NAV_LEFT_X, NAV_Y)
    time.sleep(1.2)

    # 3. 오른쪽→왼쪽 드래그 (현재 앱 카드 중앙으로 이동)
    print("  [3/7] 앱 카드 드래그 (우→좌)")
    adb.swipe(900, 1170, 450, 1170, 300)
    time.sleep(0.5)

    # 4. 위로 드래그 → 앱 종료
    print("  [4/7] 앱 카드 위로 스와이프 → 종료")
    adb.swipe(540, 1170, 540, 300, 400)
    time.sleep(0.8)

    # 5. ○ 홈 버튼 → 홈 화면
    print("  [5/7] 홈 버튼 → 홈 화면")
    adb.tap(NAV_MID_X, NAV_Y)
    time.sleep(1.2)

    # 6. 후르츠 블라스트 앱 아이콘 클릭
    print("  [6/7] 후르츠 블라스트 아이콘 클릭")
    adb.tap(APP_ICON_X, APP_ICON_Y)
    time.sleep(5.0)

    # 7. 게임시작 버튼 대기 후 클릭
    print("  [7/7] 게임시작 버튼 대기 중...")
    for attempt in range(5):
        try:
            frame = capturer.capture()
            if detector.is_game_start(frame):
                adb.tap(GAMESTART_X, GAMESTART_Y)
                print("  ✅ 게임시작 클릭 완료")
                time.sleep(2.0)
                break
            else:
                print(f"    아직 게임시작 화면 아님 (시도 {attempt+1}/5) → 3초 대기")
                time.sleep(3.0)
        except Exception as e:
            print(f"    캡처 실패: {e} → 재시도")
            time.sleep(1.0)
    else:
        # 감지 실패해도 고정 위치 클릭
        print("  ⚠️ 게임시작 감지 실패 → 고정 위치 클릭 시도")
        adb.tap(GAMESTART_X, GAMESTART_Y)
        time.sleep(2.0)

    print("  [재시작] 완료 → 게임 재개")
    print("  ──────────────────────────────\n")


# ──────────────────────────────────────────────
#  위치 생성 유틸
# ──────────────────────────────────────────────

def get_random_drop_position():
    cfg = CONFIG.device
    x_norm = random.uniform(cfg.drop_x_min, cfg.drop_x_max)
    y_norm = random.uniform(cfg.drop_y_min, cfg.drop_y_max)
    return x_norm, y_norm


def normalized_to_pixel(x_norm: float, y_norm: float):
    cfg = CONFIG.device
    x_pixel = int(x_norm * cfg.screen_width)
    y_pixel = int(y_norm * cfg.screen_height)
    return x_pixel, y_pixel


# ──────────────────────────────────────────────
#  메인
# ──────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    capturer = ScreenCapture(serial=args.device_serial)
    adb = AdbShell(serial=args.device_serial)
    detector = GameStateDetector()
    cfg = CONFIG.device

    print("=" * 60)
    print("  자동 게임 플레이 + 데이터 수집")
    print(f"  저장 경로: {args.output}")
    print(f"  클릭 간격: 0.8초 | 스크린샷 전 대기: 2초")
    print(f"  ADB: persistent shell (세션 재사용)")
    print(f"  게임오버 자동 재시작: ON")
    print(f"  클릭 범위 (정규화):")
    print(f"    X: {cfg.drop_x_min:.2f} ~ {cfg.drop_x_max:.2f}")
    print(f"    Y: {cfg.drop_y_min:.2f} ~ {cfg.drop_y_max:.2f} (매크로 방지)")
    print(f"  패턴: 클릭 10번 → 스크린샷 1장 → 게임오버 체크")
    print("  중단: Ctrl+C")
    print("=" * 60)
    print()

    count = 0
    clicks_per_screenshot = 10
    click_delay = 0.8
    screenshot_delay = 2.0

    try:
        while True:
            # ── 클릭 10번 ──
            success_taps = 0
            for i in range(clicks_per_screenshot):
                x_norm, y_norm = get_random_drop_position()
                x_pixel, y_pixel = normalized_to_pixel(x_norm, y_norm)

                print(f"  클릭 {i+1}/{clicks_per_screenshot}: ({x_pixel}, {y_pixel}) = ({x_norm:.2f}, {y_norm:.2f})", end="")

                ok = adb.tap(x_pixel, y_pixel)
                if ok:
                    success_taps += 1
                    print()

                if i < clicks_per_screenshot - 1:
                    time.sleep(click_delay)
                else:
                    time.sleep(screenshot_delay)

            print(f"  → 성공 tap: {success_taps}/{clicks_per_screenshot}")

            # ── 스크린샷 캡처 ──
            raw_frame = None
            for retry in range(3):
                try:
                    raw_frame = capturer.capture()
                    break
                except Exception as e:
                    print(f"⚠️ 캡처 실패 (시도 {retry+1}/3): {e}")
                    if retry < 2:
                        print("  → 1초 후 재시도...")
                        time.sleep(1)

            if raw_frame is None:
                print("  → 캡처 실패, 스킵\n")
                continue

            # ── 게임오버 감지 ──
            if detector.is_game_over(raw_frame):
                restart_game(adb, capturer, detector)
                continue  # 재시작 후 바로 다음 수집 루프

            # ── 저장 ──
            frame = capturer.crop_game_area(raw_frame) if args.crop else raw_frame

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"auto_{timestamp}.jpg"
            filepath = os.path.join(args.output, filename)

            if cv2.imwrite(filepath, frame):
                count += 1
                print(f"✅ [{count}] 스크린샷 저장: {filename} | 크기: {frame.shape[:2]}\n")
            else:
                print(f"❌ 이미지 저장 실패: {filename}\n")

    except KeyboardInterrupt:
        print(f"\n[수집 종료] Ctrl+C 감지")
        print(f"총 {count}장 캡처 완료.")
        print(f"저장 위치: {args.output}")
        print("\n다음 단계: Roboflow에서 라벨링 후 재학습")
    finally:
        adb.close()


if __name__ == "__main__":
    main()
