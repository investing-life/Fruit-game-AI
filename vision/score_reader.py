"""
점수 읽기 모듈 (Score Reader Module)
EasyOCR을 사용하여 게임 화면에서 점수를 추출.

읽기 대상:
  1. 인게임 점수: 상단 중앙 둥근박스 숫자 (매 스텝 reward 계산용)
  2. 게임오버 점수: Game Over 팝업 우측 트로피 옆 숫자 (episode 종료 시)
"""
from typing import Optional

import cv2
import numpy as np

from config.settings import CONFIG


class ScoreReader:
    """EasyOCR 기반 게임 점수 읽기."""

    # 인게임 점수 ROI: 전체 화면 기준 정규화 좌표
    # 상단 중앙 둥근박스 영역 (result_1.jpg 기준 "32" 위치)
    INGAME_ROI_X1 = 0.30
    INGAME_ROI_X2 = 0.70
    INGAME_ROI_Y1 = 0.04
    INGAME_ROI_Y2 = 0.11

    # 게임오버 점수 ROI: Game Over 팝업 우측 딸기 아이콘 옆 숫자
    # game over 2.jpg 기준 "748" 위치 (트로피/딸기 아이콘 제외, 숫자만 포함)
    GAMEOVER_ROI_X1 = 0.62
    GAMEOVER_ROI_X2 = 0.84
    GAMEOVER_ROI_Y1 = 0.27
    GAMEOVER_ROI_Y2 = 0.30

    def __init__(self):
        # 지연 로딩: 첫 사용 시 초기화
        self._reader = None

    def _get_reader(self):
        """EasyOCR reader 지연 초기화 (숫자 전용)."""
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(
                ["en"],
                gpu=False,
                verbose=False,
            )
        return self._reader

    def _crop_roi(
        self,
        frame: np.ndarray,
        x1_norm: float,
        y1_norm: float,
        x2_norm: float,
        y2_norm: float,
    ) -> np.ndarray:
        """정규화 좌표로 ROI 크롭."""
        h, w = frame.shape[:2]
        x1 = int(w * x1_norm)
        y1 = int(h * y1_norm)
        x2 = int(w * x2_norm)
        y2 = int(h * y2_norm)
        return frame[y1:y2, x1:x2]

    def _ocr_number(self, roi: np.ndarray) -> Optional[int]:
        """
        ROI 이미지에서 숫자를 OCR로 추출.

        Returns:
            int: 인식된 숫자. 실패 시 None.
        """
        if roi is None or roi.size == 0:
            return None

        # 전처리: 그레이스케일 + 대비 강화 (OCR 정확도 향상)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # 2x 업스케일 (작은 텍스트 인식률 향상)
        upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        # CLAHE 대비 강화
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(upscaled)

        reader = self._get_reader()
        results = reader.readtext(
            enhanced,
            allowlist="0123456789",
            detail=1,
            paragraph=False,
        )

        if not results:
            return None

        # 신뢰도 가장 높은 결과 선택
        best = max(results, key=lambda r: r[2])
        text = best[1].strip()
        confidence = best[2]

        if confidence < 0.7 or not text.isdigit():
            return None

        return int(text)

    def read_ingame_score(self, frame: np.ndarray) -> Optional[int]:
        """
        인게임 점수 읽기 (상단 중앙 둥근박스).

        Args:
            frame: 전체 화면 BGR 이미지.

        Returns:
            int: 현재 점수. 읽기 실패 시 None.
        """
        roi = self._crop_roi(
            frame,
            self.INGAME_ROI_X1,
            self.INGAME_ROI_Y1,
            self.INGAME_ROI_X2,
            self.INGAME_ROI_Y2,
        )
        return self._ocr_number(roi)

    def read_gameover_score(self, frame: np.ndarray) -> Optional[int]:
        """
        게임오버 팝업에서 최종 점수 읽기 (우측 트로피 옆 숫자).

        Args:
            frame: 전체 화면 BGR 이미지 (Game Over 팝업이 떠있는 상태).

        Returns:
            int: 최종 점수. 읽기 실패 시 None.
        """
        roi = self._crop_roi(
            frame,
            self.GAMEOVER_ROI_X1,
            self.GAMEOVER_ROI_Y1,
            self.GAMEOVER_ROI_X2,
            self.GAMEOVER_ROI_Y2,
        )
        return self._ocr_number(roi)
