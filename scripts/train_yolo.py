"""
YOLOv8 과일 검출 모델 학습 스크립트

사용법:
    python scripts/train_yolo.py --data Fruit-Game-1/data.yaml --epochs 100
    python scripts/train_yolo.py --data Fruit-Game-1/data.yaml --epochs 100 --model yolov8s.pt
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 과일 검출 모델 학습")
    parser.add_argument("--data", type=str, required=True,
                        help="data.yaml 경로 (예: Fruit-Game-1/data.yaml)")
    parser.add_argument("--model", type=str, default="yolo26n.pt",
                        help="사전학습 모델 (yolo26n.pt, yolo26s.pt, yolo26m.pt)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="학습 에폭 수")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="입력 이미지 크기")
    parser.add_argument("--batch", type=int, default=16,
                        help="배치 크기")
    parser.add_argument("--device", type=str, default="cpu",
                        help="디바이스 (cpu, 0, mps)")
    parser.add_argument("--project", type=str, default="runs/detect",
                        help="학습 결과 저장 디렉토리")
    parser.add_argument("--name", type=str, default="fruit_train",
                        help="실험 이름")
    return parser.parse_args()


def main():
    args = parse_args()

    # data.yaml 파일 존재 확인
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"❌ data.yaml 파일을 찾을 수 없습니다: {data_yaml}")
        print("먼저 python scripts/download_dataset.py를 실행하세요!")
        exit(1)

    print("=" * 60)
    print("  YOLOv8 과일 검출 모델 학습")
    print(f"  데이터셋: {data_yaml}")
    print(f"  모델: {args.model}")
    print(f"  에폭: {args.epochs}")
    print(f"  배치 크기: {args.batch}")
    print(f"  이미지 크기: {args.imgsz}")
    print(f"  디바이스: {args.device}")
    print("=" * 60)

    # YOLO 모델 로드
    model = YOLO(args.model)

    # 학습 시작
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        save_period=10,  # 10 에폭마다 저장
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("✅ 학습 완료!")
    print(f"📁 결과 경로: {args.project}/{args.name}")
    print(f"📁 Best 모델: {args.project}/{args.name}/weights/best.pt")
    print(f"📁 Last 모델: {args.project}/{args.name}/weights/last.pt")
    print("=" * 60)

    # models/ 폴더로 best 모델 복사
    best_model = Path(args.project) / args.name / "weights" / "best.pt"
    if best_model.exists():
        import shutil
        target = Path("models/yolo_fruit.pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_model, target)
        print(f"✅ Best 모델 복사: {target}")
        print("\n다음 단계: python scripts/test_yolo.py --image data/raw/fruit_xxx.jpg")


if __name__ == "__main__":
    main()
