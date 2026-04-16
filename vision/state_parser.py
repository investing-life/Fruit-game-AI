"""
상태 파서 모듈 (State Parser Module)
YOLO 검출 결과를 강화학습 환경이 사용하는 Observation 벡터로 변환.

과일 분류 기준 (전체 화면 정규화 Y 좌표 기준):
  y < BARREL_TOP_Y:
    x > NEXT_FRUIT_X  → 다음 과일 (우측 프리뷰)
    x <= NEXT_FRUIT_X → 현재 과일 (드롭퍼 아래)
  y >= BARREL_TOP_Y   → 통 안 과일
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from config.settings import CONFIG
from vision.detector import Detection

# class_id → 게임 내 과일 크기 순서 (1=가장 작음)
# config fruit_names: {0:apple, 1:blueberry, 2:coconut, 3:lemon,
#                      4:peach, 5:pear, 6:persimmon, 7:pineapple, 8:strawberry}
_CLASS_SIZE_ORDER: dict[int, int] = {
    1: 1,  # blueberry  (최소)
    8: 2,  # strawberry
    3: 3,  # lemon
    6: 4,  # persimmon
    4: 5,  # peach
    0: 6,  # apple
    5: 7,  # pear
    2: 8,  # coconut
    7: 9,  # pineapple  (현재 최대 인식)
}


@dataclass
class ParsedState:
    """분류된 게임 상태."""
    current_fruit: Optional[Detection]   # 현재 떨어뜨릴 과일
    next_fruit: Optional[Detection]      # 다음에 나올 과일
    barrel_fruits: List[Detection]       # 통 안의 과일들


class StateParser:
    """
    YOLO Detection 리스트 → numpy 관측 벡터 변환.

    Observation 구조:
        [current_fruit_class,       # 1D: 현재 떨어뜨릴 과일 (정규화: class / num_classes)
         next_fruit_class,          # 1D: 다음 과일
         fruit_0_class, fruit_0_x, fruit_0_y,   # 3D × N
         fruit_1_class, fruit_1_x, fruit_1_y,
         ...
         fruit_(N-1)_class, ...]                 # 패딩: 0으로 채움

    총 차원: 2 + (max_fruits × 3)
    """

    # 통 상단 Y 경계 (이 아래 = 통 안 과일)
    # crop 후 좌표 기준: drop_y_min(0.28) / game_area_y_max(0.81) ≈ 0.346
    BARREL_TOP_Y: float = 0.346
    # 다음 과일 프리뷰 X 경계 (이 오른쪽 + 드롭퍼 위 = 다음 과일)
    # X crop 범위가 0.0~1.0 그대로이므로 변경 없음
    NEXT_FRUIT_X: float = 0.60

    def __init__(self):
        self.max_fruits = CONFIG.env.max_fruits_on_board
        self.feature_dim = CONFIG.env.fruit_feature_dim  # 4
        self.num_classes = CONFIG.vision.num_fruit_classes  # 11
        self.obs_dim = 2 + self.max_fruits * self.feature_dim

    def classify_detections(self, detections: List[Detection]) -> ParsedState:
        """
        YOLO 검출 결과를 current / next / barrel 로 분류.

        분류 기준 (전체 화면 정규화 Y 좌표):
          y < BARREL_TOP_Y & x > NEXT_FRUIT_X  → next_fruit (우측 프리뷰)
          y < BARREL_TOP_Y & x <= NEXT_FRUIT_X → current_fruit (드롭퍼 아래)
          y >= BARREL_TOP_Y                     → barrel_fruits (통 안)

        Args:
            detections: FruitDetector.detect() 결과 (신뢰도 내림차순 정렬됨).

        Returns:
            ParsedState: 분류된 과일 상태.
        """
        current_candidates: List[Detection] = []
        next_candidates: List[Detection] = []
        barrel_fruits: List[Detection] = []

        for det in detections:
            if det.y_center < self.BARREL_TOP_Y:
                if det.x_center > self.NEXT_FRUIT_X:
                    next_candidates.append(det)
                else:
                    current_candidates.append(det)
            else:
                barrel_fruits.append(det)

        # 신뢰도 최고 검출을 current/next로 선택 (이미 내림차순 정렬됨)
        current_fruit = current_candidates[0] if current_candidates else None
        next_fruit = next_candidates[0] if next_candidates else None

        # barrel_fruits: (class_id, x, y) 사전순 정렬
        # class_id 먼저: YOLO 좌표 노이즈로 인한 순서 뒤집힘 방지 (class는 이산값으로 안정적)
        # 같은 class 내에서 x → y: 좌→우, 위→아래
        barrel_fruits.sort(key=lambda d: (-_CLASS_SIZE_ORDER.get(d.class_id, 99), d.x_center, d.y_center))

        return ParsedState(
            current_fruit=current_fruit,
            next_fruit=next_fruit,
            barrel_fruits=barrel_fruits,
        )

    def parse(
        self,
        detections: List[Detection],
        current_fruit: int = 0,
        next_fruit: int = 0,
    ) -> np.ndarray:
        """
        검출 결과를 고정 길이 관측 벡터로 변환.

        Args:
            detections: 통 안 과일 리스트 (barrel_fruits).
            current_fruit: 현재 떨어뜨릴 과일 클래스 ID (0~10).
            next_fruit: 다음에 나올 과일 클래스 ID (0~10).

        Returns:
            np.ndarray: (obs_dim,) float32 관측 벡터, 모든 값 0.0~1.0.
        """
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        # 현재 / 다음 과일 (정규화)
        obs[0] = current_fruit / max(self.num_classes - 1, 1)
        obs[1] = next_fruit / max(self.num_classes - 1, 1)

        # 바닥 과일 정보 (최대 N개, 나머지는 0 패딩)
        n = min(len(detections), self.max_fruits)
        for i in range(n):
            det = detections[i]
            offset = 2 + i * self.feature_dim
            obs[offset + 0] = det.class_id / max(self.num_classes - 1, 1)
            obs[offset + 1] = np.clip(det.x_center, 0.0, 1.0)
            obs[offset + 2] = np.clip(det.y_center, 0.0, 1.0)

        return obs

    def parse_from_detections(self, detections: List[Detection]) -> Tuple[np.ndarray, ParsedState]:
        """
        전체 검출 결과를 받아 분류 + 관측 벡터 변환을 한 번에 수행.

        Args:
            detections: FruitDetector.detect() 전체 결과.

        Returns:
            (obs_vector, parsed_state)
        """
        state = self.classify_detections(detections)

        current_id = state.current_fruit.class_id if state.current_fruit else 0
        next_id = state.next_fruit.class_id if state.next_fruit else 0

        obs = self.parse(state.barrel_fruits, current_id, next_id)
        return obs, state

    def get_observation_dim(self) -> int:
        """관측 벡터 차원 반환."""
        return self.obs_dim
