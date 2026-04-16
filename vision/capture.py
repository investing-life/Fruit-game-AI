"""
화면 캡처 모듈 (Screen Capture Module)
ADB screencap 명령으로 안드로이드 디바이스의 현재 화면을 캡처하여 numpy 배열로 반환.
"""
import subprocess
import time
from typing import Optional

import cv2
import numpy as np

from config.settings import CONFIG


class ScreenCapture:
    """ADB를 이용한 안드로이드 화면 캡처."""

    def __init__(self, serial: Optional[str] = None):
        self.serial = serial or CONFIG.device.serial
        self._adb_prefix = ["adb"]
        if self.serial:
            self._adb_prefix += ["-s", self.serial]

        self._prev_frame: Optional[np.ndarray] = None

    def capture(self) -> np.ndarray:
        """
        현재 화면을 캡처하여 BGR numpy 배열로 반환.

        Returns:
            np.ndarray: (H, W, 3) BGR 이미지.

        Raises:
            RuntimeError: ADB screencap 실패 시.
        """
        try:
            # ADB screencap → PNG 바이트 → numpy 디코딩
            result = subprocess.run(
                self._adb_prefix + ["exec-out", "screencap", "-p"],
                capture_output=True,
                timeout=10,
            )
            if result.returncode != 0:
                raise RuntimeError(f"ADB screencap failed: {result.stderr.decode()}")

            img_array = np.frombuffer(result.stdout, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            if frame is None:
                raise RuntimeError("Failed to decode screenshot")

            return frame

        except subprocess.TimeoutExpired:
            raise RuntimeError("ADB screencap timed out")

    def is_screen_stable(self) -> bool:
        """
        연속 두 프레임 간 차이를 비교하여 화면이 안정(물리 시뮬레이션 완료)됐는지 판별.

        Returns:
            bool: 화면 변화가 임계값 이하이면 True.
        """
        current = self.capture()
        if self._prev_frame is None:
            self._prev_frame = current
            return False

        # 그레이스케일 변환 후 차이 계산
        gray_prev = cv2.cvtColor(self._prev_frame, cv2.COLOR_BGR2GRAY)
        gray_curr = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_prev, gray_curr)
        diff_ratio = np.mean(diff) / 255.0

        self._prev_frame = current
        return diff_ratio < CONFIG.device.stable_pixel_threshold

    def wait_until_stable(self) -> np.ndarray:
        """
        화면이 안정될 때까지 대기한 뒤 최종 프레임 반환.
        stable_consecutive_count 횟수만큼 연속으로 안정 판정돼야 완료로 인정.
        최대 대기 시간을 초과하면 현재 프레임을 그대로 반환.

        Returns:
            np.ndarray: 안정된 화면의 BGR 이미지.
        """
        start = time.time()
        interval = CONFIG.device.stable_check_interval
        max_wait = CONFIG.device.stable_check_max_wait
        required = CONFIG.device.stable_consecutive_count

        # 최소 1회 초기 대기
        time.sleep(CONFIG.device.action_delay_sec)

        consecutive = 0
        while time.time() - start < max_wait:
            if self.is_screen_stable():
                consecutive += 1
                if consecutive >= required:
                    break
            else:
                consecutive = 0
            time.sleep(interval)

        return self.capture()

    def crop_game_area(self, frame: np.ndarray) -> np.ndarray:
        """
        전체 화면에서 게임 영역만 크롭.

        Args:
            frame: 전체 화면 BGR 이미지.

        Returns:
            np.ndarray: 크롭된 게임 영역 이미지.
        """
        h, w = frame.shape[:2]
        cfg = CONFIG.device
        y1 = int(h * cfg.game_area_y_min)
        y2 = int(h * cfg.game_area_y_max)
        x1 = int(w * cfg.game_area_x_min)
        x2 = int(w * cfg.game_area_x_max)
        return frame[y1:y2, x1:x2]
