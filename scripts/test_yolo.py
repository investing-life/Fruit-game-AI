"""
YOLOv8 모델 테스트 및 추론 스크립트

사용법:
    python scripts/test_yolo.py --image data/raw/fruit_20260411_071422_158266.jpg
    python scripts/test_yolo.py --image data/raw/fruit_20260411_071422_158266.jpg --model runs/detect/fruit_train/weights/best.pt
"""
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 모델 테스트")
    parser.add_argument("--image", type=str, required=True,
                        help="테스트할 이미지 경로")
    parser.add_argument("--model", type=str, default="models/yolo_fruit.pt",
                        help="학습된 모델 경로")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="신뢰도 임계값")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU 임계값")
    parser.add_argument("--save", type=str, default="data/test_result.jpg",
                        help="결과 이미지 저장 경로")
    parser.add_argument("--show", action="store_true",
                        help="결과를 화면에 표시")
    return parser.parse_args()


def main():
    args = parse_args()

    # 이미지 경로 확인
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ 이미지를 찾을 수 없습니다: {image_path}")
        exit(1)

    # 모델 경로 확인
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ 모델을 찾을 수 없습니다: {model_path}")
        print("먼저 python scripts/train_yolo.py를 실행하세요!")
        exit(1)

    print("=" * 60)
    print("  YOLOv8 과일 검출 테스트")
    print(f"  이미지: {image_path}")
    print(f"  모델: {model_path}")
    print(f"  신뢰도 임계값: {args.conf}")
    print("=" * 60)

    # YOLO 모델 로드
    model = YOLO(str(model_path))

    # 추론
    results = model.predict(
        source=str(image_path),
        conf=args.conf,
        iou=args.iou,
        save=False,
        verbose=False,
    )

    # 결과 처리
    result = results[0]
    image = cv2.imread(str(image_path))

    print(f"\n🔍 검출 결과: {len(result.boxes)} 개의 과일 발견")
    print("-" * 60)

    # YOLO 모델에 저장된 영어 클래스명 사용 (OpenCV 한글 미지원)
    model_names = result.names

    for i, box in enumerate(result.boxes):
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        fruit_name = model_names.get(cls, f"Unknown_{cls}")
        print(f"  [{i+1}] {fruit_name} (Class {cls}) - 신뢰도: {conf:.2%}")
        print(f"       위치: ({cx}, {cy}), 크기: {x2-x1}x{y2-y1}")

        # 바운딩 박스 그리기
        color = (0, 255, 0)  # 초록색
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # 라벨 표시
        label = f"{fruit_name} {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - label_size[1] - 5), (x1 + label_size[0], y1), color, -1)
        cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 결과 저장
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), image)
    print("-" * 60)
    print(f"✅ 결과 저장: {save_path}")

    # 화면에 표시
    if args.show:
        cv2.imshow("YOLOv8 Detection Result", image)
        print("아무 키나 누르면 종료됩니다...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
