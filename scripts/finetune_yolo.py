"""
YOLO26 과일 검출 모델 파인튜닝 스크립트

기존 학습된 모델(yolo26n.pt 또는 models/yolo_fruit.pt)에서 추가 학습.
새로 수집된 데이터를 포함한 전체 데이터셋으로 파인튜닝.

데이터셋 구성 (data/Fruit Game.yolo26/):
  - train: 766개 (backup 602 + 신규 164)
  - valid:  50개 (신규 데이터에서 분리)

사용법:
    # 기본 (현재 모델에서 파인튜닝)
    python scripts/finetune_yolo.py

    # 에폭 수 조정
    python scripts/finetune_yolo.py --epochs 80

    # 백본 동결 레이어 수 조정 (0 = 전체 학습)
    python scripts/finetune_yolo.py --freeze 0

    # 특정 모델에서 시작
    python scripts/finetune_yolo.py --model runs/fruit_finetune/weights/best.pt
"""
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO


DATA_YAML = "data/Fruit Game.yolo26/data.yaml"
DEFAULT_MODEL = "models/yolo_fruit.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO26 과일 검출 모델 파인튜닝")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"파인튜닝 시작 모델 (기본: {DEFAULT_MODEL})")
    parser.add_argument("--data", type=str, default=DATA_YAML,
                        help=f"data.yaml 경로 (기본: {DATA_YAML})")
    parser.add_argument("--epochs", type=int, default=50,
                        help="추가 학습 에폭 수 (기본: 50)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="입력 이미지 크기 (기본: 640)")
    parser.add_argument("--batch", type=int, default=16,
                        help="배치 크기 (기본: 16)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="초기 학습률 — 파인튜닝은 낮게 설정 (기본: 1e-4)")
    parser.add_argument("--freeze", type=int, default=10,
                        help="동결할 레이어 수 (기본: 10, 0 = 전체 학습)")
    parser.add_argument("--device", type=str, default="mps",
                        help="디바이스 (cpu | 0 | mps)")
    parser.add_argument("--project", type=str, default="runs/detect",
                        help="학습 결과 저장 루트 디렉토리")
    parser.add_argument("--name", type=str, default="fruit_finetune",
                        help="실험 이름")
    return parser.parse_args()


def main():
    args = parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"data.yaml 파일을 찾을 수 없습니다: {data_yaml}")
        exit(1)

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 scripts/train_yolo.py로 초기 학습을 완료하거나 --model 경로를 확인하세요.")
        exit(1)

    print("=" * 60)
    print("  YOLO26 과일 검출 파인튜닝")
    print(f"  기반 모델  : {model_path}")
    print(f"  데이터셋   : {data_yaml}")
    print(f"  에폭       : {args.epochs}")
    print(f"  배치       : {args.batch}")
    print(f"  학습률     : {args.lr}")
    print(f"  동결 레이어: {args.freeze} (0 = 전체 학습)")
    print(f"  디바이스   : {args.device}")
    print("=" * 60)

    model = YOLO(str(model_path))

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        lrf=0.01,           # 최종 학습률 = lr0 * lrf
        warmup_epochs=3,
        freeze=args.freeze if args.freeze > 0 else None,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,      # 기존 실험 폴더 덮어쓰기 허용
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        # augmentation — 파인튜닝에서는 약하게
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
    )

    print("\n" + "=" * 60)
    print("파인튜닝 완료!")
    best = Path(args.project) / args.name / "weights" / "best.pt"
    last = Path(args.project) / args.name / "weights" / "last.pt"
    print(f"Best 모델: {best}")
    print(f"Last 모델: {last}")
    print("=" * 60)

    if best.exists():
        target = Path("models/yolo_fruit.pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, target)
        print(f"Best 모델 -> {target} 복사 완료")


if __name__ == "__main__":
    main()
