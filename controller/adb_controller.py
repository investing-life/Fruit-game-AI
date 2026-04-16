"""
ADB 제어 모듈 (ADB Controller Module)
PPO 에이전트의 Action(0.0~1.0)을 실제 디바이스 터치 좌표로 변환하여 실행.

AdbShell: persistent shell 세션을 유지하여 매 명령마다 프로세스를 새로 여는
오버헤드(USB 핸드셰이크 + 프로세스 생성)를 제거.
"""
import select
import subprocess
import time
from typing import TYPE_CHECKING, Optional

from config.settings import CONFIG

if TYPE_CHECKING:
    from vision.capture import ScreenCapture


# 재시작 시퀀스 좌표 (1080x2340 Galaxy S24 기준)
_NAV_Y         = 2270   # 하단 네비게이션 바 Y
_NAV_LEFT_X    = 180    # ||| 최근 앱 버튼 X
_NAV_MID_X     = 540    # ○ 홈 버튼 X
_APP_ICON_X    = 327    # 후르츠 블라스트 아이콘 X
_APP_ICON_Y    = 216    # 후르츠 블라스트 아이콘 Y
_GAMESTART_X   = 540    # 게임시작 버튼 X
_GAMESTART_Y   = 1790   # 게임시작 버튼 Y
_GAMESTART_THRESH = 0.75  # 게임시작 템플릿 매칭 임계값


class AdbShell:
    """
    ADB shell 세션을 하나 열어두고 재사용.
    매번 adb shell을 새로 여는 오버헤드를 제거.
    """

    def __init__(self, serial: Optional[str] = None):
        self._serial = serial
        self._proc = self._open()

    def _open(self) -> subprocess.Popen:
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
            print(f"[ADB] shell timeout: {shell_cmd[:60]}")
            return False
        except (BrokenPipeError, OSError):
            print("[ADB] shell 연결 끊김 → 재연결")
            self._proc = self._open()
            return False

    def tap(self, x: int, y: int) -> bool:
        return self._send(f"input tap {x} {y}")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
        return self._send(
            f"input swipe {x1} {y1} {x2} {y2} {duration_ms}",
            timeout=5.0,
        )

    def close(self) -> None:
        try:
            self._proc.stdin.write(b"exit\n")
            self._proc.stdin.flush()
            self._proc.wait(timeout=2)
        except Exception:
            self._proc.kill()


class ADBController:
    """ADB를 이용한 안드로이드 디바이스 터치 제어."""

    def __init__(self, serial: Optional[str] = None):
        self.serial = serial or CONFIG.device.serial
        self.shell = AdbShell(serial=self.serial)

        self.screen_w = CONFIG.device.screen_width
        self.screen_h = CONFIG.device.screen_height
        # 드롭 Y: min~max 중간값 사용
        cfg = CONFIG.device
        self.drop_y = (cfg.drop_y_min + cfg.drop_y_max) / 2

        # 게임시작 버튼 템플릿 (재시작 시퀀스용)
        self._tmpl_gamestart = self._load_gamestart_template()

    @staticmethod
    def _load_gamestart_template():
        import cv2
        import numpy as np

        tmpl_path = "data/auto_collected/tmpl_gamestart.jpg"
        raw = cv2.imread(tmpl_path)
        if raw is None:
            print(f"[ADB] 경고: gamestart 템플릿 로드 실패 - {tmpl_path}")
            return None
        # 648px 소스 → 1080px 스케일 업스케일
        scale = 1080 / 648
        new_w = int(raw.shape[1] * scale)
        new_h = int(raw.shape[0] * scale)
        return cv2.resize(raw, (new_w, new_h))

    # ──────────────────────────────────────────
    #  핵심: 과일 드롭 액션
    # ──────────────────────────────────────────
    def drop_fruit(self, action_x: float) -> None:
        """
        정규화된 X 좌표에 과일를 드롭 (터치).

        Args:
            action_x: 0.0 (좌측 끝) ~ 1.0 (우측 끝) 사이의 에이전트 출력값.
        """
        cfg = CONFIG.device

        # 에이전트 액션(0~1) → 드롭 가능 범위로 리매핑
        mapped_x = cfg.drop_x_min + action_x * (cfg.drop_x_max - cfg.drop_x_min)
        mapped_x = max(cfg.drop_x_min, min(mapped_x, cfg.drop_x_max))

        # 정규화 좌표 → 픽셀 좌표 변환
        pixel_x = int(mapped_x * self.screen_w)
        pixel_y = int(self.drop_y * self.screen_h)

        self.shell.tap(pixel_x, pixel_y)

    # ──────────────────────────────────────────
    #  게임 재시작 시퀀스
    # ──────────────────────────────────────────
    def restart_game(self, capturer: "ScreenCapture") -> None:
        """
        게임오버 후 앱 재시작 시퀀스 (auto_collect.py 기반).

        1) 하단 스와이프 → 네비게이션 바 표시
        2) ||| 버튼 → 최근 앱 목록
        3) 우→좌 드래그 (앱 카드 이동)
        4) 위로 드래그 → 앱 종료
        5) ○ 홈 버튼
        6) 후르츠 블라스트 아이콘 클릭
        7) 게임시작 버튼 대기 후 클릭

        Args:
            capturer: 게임시작 버튼 감지를 위한 ScreenCapture 인스턴스.
        """
        print("\n[재시작] 게임오버 → 앱 재시작 시퀀스 시작")

        # 1. 하단에서 위로 스와이프 → 네비바 표시
        print("  [1/7] 하단 스와이프 → 네비바 표시")
        self.shell.swipe(540, 2310, 540, 2000, 200)
        time.sleep(0.8)

        # 2. ||| 최근 앱 버튼 클릭
        print("  [2/7] 최근 앱 버튼 클릭")
        self.shell.tap(_NAV_LEFT_X, _NAV_Y)
        time.sleep(1.2)

        # 3. 우→좌 드래그 (현재 앱 카드 중앙으로)
        print("  [3/7] 앱 카드 드래그 (우→좌)")
        self.shell.swipe(900, 1170, 450, 1170, 300)
        time.sleep(0.5)

        # 4. 위로 드래그 → 앱 종료
        print("  [4/7] 앱 카드 위로 스와이프 → 종료")
        self.shell.swipe(540, 1170, 540, 300, 400)
        time.sleep(0.8)

        # 5. ○ 홈 버튼
        print("  [5/7] 홈 버튼 → 홈 화면")
        self.shell.tap(_NAV_MID_X, _NAV_Y)
        time.sleep(1.2)

        # 6. 후르츠 블라스트 아이콘 클릭
        print("  [6/7] 후르츠 블라스트 아이콘 클릭")
        self.shell.tap(_APP_ICON_X, _APP_ICON_Y)
        time.sleep(5.0)

        # 7. 게임시작 버튼 대기 후 클릭
        print("  [7/7] 게임시작 버튼 대기 중...")
        for attempt in range(5):
            try:
                frame = capturer.capture()
                if self._is_gamestart_screen(frame):
                    self.shell.tap(_GAMESTART_X, _GAMESTART_Y)
                    print("  ✅ 게임시작 클릭 완료")
                    time.sleep(2.0)
                    break
                else:
                    print(f"    아직 게임시작 화면 아님 (시도 {attempt + 1}/5) → 3초 대기")
                    time.sleep(3.0)
            except Exception as e:
                print(f"    캡처 실패: {e} → 재시도")
                time.sleep(1.0)
        else:
            print("  ⚠️ 게임시작 감지 실패 → 고정 위치 클릭 시도")
            self.shell.tap(_GAMESTART_X, _GAMESTART_Y)
            time.sleep(2.0)

        print("[재시작] 완료 → 게임 재개\n")

    def _is_gamestart_screen(self, frame) -> bool:
        """게임시작 버튼 화면 여부 판별 (템플릿 매칭)."""
        import cv2

        if self._tmpl_gamestart is None:
            return False
        h, w = frame.shape[:2]
        th, tw = self._tmpl_gamestart.shape[:2]
        if th > h or tw > w:
            return False
        result = cv2.matchTemplate(frame, self._tmpl_gamestart, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return max_val >= _GAMESTART_THRESH

    # ──────────────────────────────────────────
    #  디바이스 유틸
    # ──────────────────────────────────────────
    def check_device_connected(self) -> bool:
        """ADB 디바이스 연결 상태 확인."""
        try:
            result = subprocess.run(
                ["adb"] + (["-s", self.serial] if self.serial else []) + ["get-state"],
                capture_output=True, timeout=5, text=True,
            )
            return result.stdout.strip() == "device"
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def get_screen_resolution(self) -> tuple[int, int]:
        """디바이스 화면 해상도 조회."""
        result = subprocess.run(
            ["adb"] + (["-s", self.serial] if self.serial else []) + ["shell", "wm", "size"],
            capture_output=True, timeout=5, text=True,
        )
        size_str = result.stdout.strip().split(":")[-1].strip()
        w, h = map(int, size_str.split("x"))
        self.screen_w = w
        self.screen_h = h
        return w, h

    def close(self) -> None:
        """ADB shell 세션 종료."""
        self.shell.close()
