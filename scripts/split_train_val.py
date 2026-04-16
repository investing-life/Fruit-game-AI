"""
Train/Val 데이터셋 분리 스크립트 (8:2)

사용법:
    python scripts/split_train_val.py --dataset "data/Fruit Game.yolo26"
"""
import argparse
import shutil
from pathlib import Path
import random


def parse_args():
    parser = argparse.ArgumentParser(description="Train/Val 데이터셋 8:2 분리")
    parser.add_argument("--dataset", type=str, required=True,
                        help="데이터셋 경로 (예: data/Fruit Game.yolo26)")
    parser.add_argument("--split-ratio", type=float, default=0.8,
                        help="Train 비율 (기본: 0.8)")
    parser.add_argument("--seed", type=int, default=42,
                        help="랜덤 시드")
    return parser.parse_args()


def main():
    args = parse_args()
    
    dataset_dir = Path(args.dataset)
    train_images_dir = dataset_dir / "train" / "images"
    train_labels_dir = dataset_dir / "train" / "labels"
    
    # Valid 폴더 생성
    valid_images_dir = dataset_dir / "valid" / "images"
    valid_labels_dir = dataset_dir / "valid" / "labels"
    valid_images_dir.mkdir(parents=True, exist_ok=True)
    valid_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 모든 이미지 파일 찾기
    image_files = list(train_images_dir.glob("*.jpg")) + list(train_images_dir.glob("*.png"))
    
    print("=" * 60)
    print("  Train/Val 데이터셋 분리 (8:2)")
    print(f"  데이터셋: {dataset_dir}")
    print(f"  총 이미지: {len(image_files)}장")
    print(f"  Train 비율: {args.split_ratio:.1%}")
    print("=" * 60)
    
    # 랜덤 셔플
    random.seed(args.seed)
    random.shuffle(image_files)
    
    # 8:2 분할
    split_idx = int(len(image_files) * args.split_ratio)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    print(f"\n분할 결과:")
    print(f"  Train: {len(train_files)}장")
    print(f"  Valid: {len(val_files)}장")
    
    # Validation 파일 이동
    print(f"\n이동 중...")
    moved_count = 0
    
    for img_file in val_files:
        # 이미지 파일 이동
        label_file = train_labels_dir / (img_file.stem + ".txt")
        
        if label_file.exists():
            # 이미지 이동
            shutil.move(str(img_file), str(valid_images_dir / img_file.name))
            # 라벨 이동
            shutil.move(str(label_file), str(valid_labels_dir / label_file.name))
            moved_count += 1
        else:
            print(f"⚠️ 라벨 없음: {label_file.name}")
    
    print(f"✅ {moved_count}개 파일 이동 완료")
    
    # 결과 확인
    final_train_count = len(list(train_images_dir.glob("*.jpg"))) + len(list(train_images_dir.glob("*.png")))
    final_val_count = len(list(valid_images_dir.glob("*.jpg"))) + len(list(valid_images_dir.glob("*.png")))
    
    print(f"\n최종 결과:")
    print(f"  Train: {final_train_count}장 (train/images)")
    print(f"  Valid: {final_val_count}장 (valid/images)")
    
    # data.yaml 업데이트 안내
    print(f"\n📝 다음 단계:")
    print(f"  data/fruit_game.yaml 파일에서:")
    print(f"  val: train/images → val: valid/images 로 수정")


if __name__ == "__main__":
    main()
