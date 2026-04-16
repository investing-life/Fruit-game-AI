"""
YOLO 학습 데이터 수집 스크립트 (Data Collection Script)
게임 화면을 주기적으로 캡처하여 YOLO 모델 학습용 이미지를 수집.

사용법:
    python scripts/collect_data.py --output data/raw --interval 2
    --> 2초 간격으로 화면 캡처하여 data/raw/ 폴더에 저장.
    --> 이후 CVAT, Roboflow 등에서 라벨링.
"""
import argparse
import os
import sys
import time
from datetime import datetime

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision.capture import ScreenCapture


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 학습 데이터 수집")
    parser.add_argument("--output", type=str, default="data/raw",
                        help="이미지 저장 폴더")
    parser.add_argument("--interval", type=float, default=2.0,
                        help="캡처 간격 (초)")
    parser.add_argument("--count", type=int, default=500,
                        help="최대 캡처 수 (0 = 무한)")
    parser.add_argument("--device-serial", type=str, default=None,
                        help="ADB 디바이스 시리얼")
    parser.add_argument("--crop", action="store_true",
                        help="게임 영역만 크롭")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    capturer = ScreenCapture(serial=args.device_serial)

    print("=" * 60)
    print("  YOLO 학습 데이터 수집")
    print(f"  저장 경로: {args.output}")
    print(f"  캡처 간격: {args.interval}초")
    print(f"  최대 캡처: {args.count if args.count > 0 else '무한'}")
    print("  중단: Ctrl+C")
    print("=" * 60)

    count = 0
    try:
        while args.count == 0 or count < args.count:
            frame = capturer.capture()

            if args.crop:
                frame = capturer.crop_game_area(frame)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"fruit_{timestamp}.jpg"
            filepath = os.path.join(args.output, filename)

            cv2.imwrite(filepath, frame)
            count += 1
            print(f"  [{count}] 저장: {filename} | 크기: {frame.shape[:2]}")

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print(f"\n[수집 종료] 총 {count}장 캡처 완료.")

    print(f"[완료] {args.output} 폴더에 {count}장 저장됨.")
    print("다음 단계: CVAT 또는 Roboflow에서 바운딩 박스 라벨링을 진행하세요.")


if __name__ == "__main__":
    main()
