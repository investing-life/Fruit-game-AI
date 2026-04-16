"""
데이터셋 train/val 분할 후 YOLO26 학습 실행
- train/images + train/labels 를 읽어 90:10으로 분할
- valid/images + valid/labels 폴더 생성 후 복사
- data.yaml 업데이트 후 학습 시작

추가학습 (fine-tuning):
  python scripts/split_and_train.py --finetune
  → models/yolo_fruit.pt 에서 이어서 학습 (valid 유지, 새 train 이미지만 반영)
"""
import argparse
import os
import sys
import random
import shutil

# ── 경로 설정 ──────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "data", "Fruit Game.yolo26")
TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LBL_DIR = os.path.join(DATASET_DIR, "train", "labels")
VALID_IMG_DIR = os.path.join(DATASET_DIR, "valid", "images")
VALID_LBL_DIR = os.path.join(DATASET_DIR, "valid", "labels")
YAML_PATH     = os.path.join(DATASET_DIR, "data.yaml")

VAL_RATIO = 0.1   # 10% → 약 40장
SEED      = 42


def split_dataset():
    images = sorted([
        f for f in os.listdir(TRAIN_IMG_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if not images:
        print(f"[ERROR] 이미지가 없습니다: {TRAIN_IMG_DIR}")
        sys.exit(1)

    random.seed(SEED)
    random.shuffle(images)

    n_val   = max(1, int(len(images) * VAL_RATIO))
    val_set = set(images[:n_val])

    print(f"[split] 전체 {len(images)}장  →  train {len(images)-n_val}장 / val {n_val}장")

    os.makedirs(VALID_IMG_DIR, exist_ok=True)
    os.makedirs(VALID_LBL_DIR, exist_ok=True)

    moved = 0
    for img_name in val_set:
        stem = os.path.splitext(img_name)[0]
        lbl_name = stem + ".txt"

        src_img = os.path.join(TRAIN_IMG_DIR, img_name)
        src_lbl = os.path.join(TRAIN_LBL_DIR, lbl_name)
        dst_img = os.path.join(VALID_IMG_DIR, img_name)
        dst_lbl = os.path.join(VALID_LBL_DIR, lbl_name)

        shutil.move(src_img, dst_img)
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, dst_lbl)

        moved += 1

    print(f"[split] valid 폴더로 이동 완료: {moved}장")


def update_yaml():
    with open(YAML_PATH, "r") as f:
        content = f.read()

    # val 경로가 이미 valid를 가리키면 스킵
    if "valid/images" in content:
        print(f"[yaml] 이미 valid 경로 설정됨, 스킵")
        return

    lines = content.splitlines()
    new_lines = []
    for line in lines:
        if line.startswith("val:"):
            new_lines.append("val: valid/images")
        else:
            new_lines.append(line)

    with open(YAML_PATH, "w") as f:
        f.write("\n".join(new_lines) + "\n")

    print(f"[yaml] val 경로 → valid/images 업데이트 완료")


def train(finetune: bool = False):
    from ultralytics import YOLO

    base_model = "models/yolo_fruit.pt" if finetune else "yolo26n.pt"
    run_name   = "fruit_yolo26_v2" if finetune else "fruit_yolo26"
    epochs     = 50 if finetune else 100

    print(f"\n[train] YOLO26 {'추가학습 (fine-tune)' if finetune else '신규 학습'} 시작")
    print(f"  base model : {base_model}")
    print(f"  epochs     : {epochs}")

    model = YOLO(base_model)
    model.train(
        data=YAML_PATH,
        epochs=epochs,
        imgsz=640,
        batch=16,
        degrees=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.3,
        translate=0.1,
        mosaic=1.0,
        project="runs",
        name=run_name,
    )
    best_pt = os.path.join("runs", run_name, "weights", "best.pt")
    deploy_pt = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "yolo_fruit.pt"
    )
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, deploy_pt)
        print(f"\n[train] 완료! best.pt → models/yolo_fruit.pt 복사됨")
    else:
        print(f"\n[train] 완료! 저장 위치: {best_pt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true",
                        help="models/yolo_fruit.pt 에서 이어서 추가학습")
    args = parser.parse_args()

    # valid 폴더가 이미 있으면 분할 스킵
    if os.path.isdir(VALID_IMG_DIR) and len(os.listdir(VALID_IMG_DIR)) > 0:
        print(f"[split] valid 폴더 이미 존재 ({len(os.listdir(VALID_IMG_DIR))}장), 분할 스킵")
    else:
        split_dataset()

    update_yaml()
    train(finetune=args.finetune)
