"""
YOLO 과일 감지 모듈 (Fruit Detector Module)
YOLO26 모델을 사용하여 게임 화면에서 과일을 인식하고 바운딩 박스 정보를 반환.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config.settings import CONFIG

# 과일 크기 순서 (작을수록 작은 과일) — 겹침 시 큰 과일 기준 유지
_CLASS_SIZE_ORDER: dict[int, int] = {
    1: 1,  # blueberry
    8: 2,  # strawberry
    3: 3,  # lemon
    6: 4,  # persimmon
    4: 5,  # peach
    0: 6,  # apple
    5: 7,  # pear
    2: 8,  # coconut
    7: 9,  # pineapple
}

# 겹침 판정 IoU 임계값: 이 이상이면 같은 과일의 중복 검출로 간주
DEDUP_IOU_THRESHOLD = 0.25


@dataclass
class Detection:
    """단일 과일 검출 결과."""
    class_id: int       # 과일 종류 (0~10)
    x_center: float     # 정규화된 중심 X (0.0~1.0)
    y_center: float     # 정규화된 중심 Y (0.0~1.0)
    width: float        # 정규화된 너비
    height: float       # 정규화된 높이
    confidence: float   # 검출 신뢰도
    radius: float       # 정규화된 반지름 (≈ max(w, h) / 2)

    @property
    def class_name(self) -> str:
        return CONFIG.vision.fruit_names.get(self.class_id, f"unknown_{self.class_id}")


class FruitDetector:
    """YOLO26 기반 과일 객체 감지기."""

    def __init__(self, model_path: Optional[str] = None):
        from ultralytics import YOLO

        path = model_path or CONFIG.vision.model_path
        self.model = YOLO(path)
        self.conf_threshold = CONFIG.vision.confidence_threshold
        self.iou_threshold = CONFIG.vision.iou_threshold
        self.input_size = CONFIG.vision.input_size

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        화면 이미지에서 과일을 감지하여 Detection 리스트 반환.

        Args:
            frame: BGR 이미지 (numpy 배열).

        Returns:
            List[Detection]: 감지된 과일 리스트 (모든 좌표 0.0~1.0 정규화).
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            device=CONFIG.vision.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results or len(results) == 0:
            return detections

        result = results[0]
        img_h, img_w = frame.shape[:2]

        for box in result.boxes:
            # YOLO xyxy → 정규화 중심 좌표 + 크기
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())

            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            radius = max(w, h) / 2

            detections.append(Detection(
                class_id=cls_id,
                x_center=cx,
                y_center=cy,
                width=w,
                height=h,
                confidence=conf,
                radius=radius,
            ))

        # 신뢰도 내림차순 정렬
        detections.sort(key=lambda d: d.confidence, reverse=True)
        # 크기 기반 중복 제거 (다른 클래스 간 겹침 처리)
        detections = self._deduplicate(detections)
        return detections

    def _deduplicate(self, detections: List[Detection]) -> List[Detection]:
        """
        겹치는 검출 결과 제거 (cross-class 중복 처리).

        YOLO NMS는 같은 클래스 내 중복만 제거하므로,
        서로 다른 클래스가 같은 위치에 잡히는 경우를 여기서 처리.

        규칙:
          - IoU > DEDUP_IOU_THRESHOLD인 쌍에서 더 큰 과일만 유지
          - 같은 클래스면 confidence 높은 것 유지 (YOLO NMS로 이미 처리됐지만 방어적으로)
        """
        if len(detections) <= 1:
            return detections

        keep = [True] * len(detections)

        for i in range(len(detections)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(detections)):
                if not keep[j]:
                    continue
                if self._iou(detections[i], detections[j]) <= DEDUP_IOU_THRESHOLD:
                    continue
                # 겹침 판정: 더 큰 과일 유지
                size_i = _CLASS_SIZE_ORDER.get(detections[i].class_id, 0)
                size_j = _CLASS_SIZE_ORDER.get(detections[j].class_id, 0)
                if size_i >= size_j:
                    keep[j] = False
                else:
                    keep[i] = False
                    break  # i가 제거됐으므로 i의 나머지 비교 불필요

        return [d for d, k in zip(detections, keep) if k]

    @staticmethod
    def _iou(a: Detection, b: Detection) -> float:
        """두 Detection 박스의 IoU 계산."""
        ax1, ay1 = a.x_center - a.width / 2, a.y_center - a.height / 2
        ax2, ay2 = a.x_center + a.width / 2, a.y_center + a.height / 2
        bx1, by1 = b.x_center - b.width / 2, b.y_center - b.height / 2
        bx2, by2 = b.x_center + b.width / 2, b.y_center + b.height / 2

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter = (ix2 - ix1) * (iy2 - iy1)
        union = a.width * a.height + b.width * b.height - inter
        return inter / union if union > 0 else 0.0

    def detect_with_visualization(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, List[Detection]]:
        """
        감지 결과를 시각화한 이미지와 Detection 리스트를 함께 반환 (디버깅용).

        Returns:
            (annotated_frame, detections)
        """
        import cv2

        detections = self.detect(frame)
        annotated = frame.copy()
        h, w = frame.shape[:2]

        for det in detections:
            x1 = int((det.x_center - det.width / 2) * w)
            y1 = int((det.y_center - det.height / 2) * h)
            x2 = int((det.x_center + det.width / 2) * w)
            y2 = int((det.y_center + det.height / 2) * h)

            color = self._class_color(det.class_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 5)

            label = f"{det.class_name} {det.confidence:.2f}"
            font_scale = 1.25
            thickness = 3
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(
                annotated, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness,
            )

        return annotated, detections

    @staticmethod
    def _class_color(class_id: int) -> tuple:
        """클래스별 고유 색상 (BGR)."""
        colors = [
            (0, 0, 255),    # 체리 - 빨강
            (0, 100, 255),  # 딸기 - 주황빨강
            (128, 0, 128),  # 포도 - 보라
            (0, 165, 255),  # 오렌지
            (0, 200, 200),  # 감
            (0, 255, 0),    # 사과 - 초록
            (200, 255, 200),# 배 - 연녹
            (180, 200, 255),# 복숭아 - 핑크
            (0, 255, 255),  # 파인애플 - 노랑
            (100, 255, 100),# 멜론 - 연두
            (0, 128, 0),    # 수박 - 진녹
        ]
        return colors[class_id % len(colors)]
