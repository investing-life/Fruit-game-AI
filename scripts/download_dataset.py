"""
Roboflow에서 라벨링된 데이터셋 다운로드 스크립트

사용법:
    pip install roboflow python-dotenv
    python scripts/download_dataset.py
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "project-w7ni8")
PROJECT = os.getenv("ROBOFLOW_PROJECT", "Fruit Game")
VERSION = int(os.getenv("ROBOFLOW_VERSION", "1"))

if not ROBOFLOW_API_KEY or ROBOFLOW_API_KEY == "your-api-key-here":
    print("❌ .env 파일에 ROBOFLOW_API_KEY를 설정하세요!")
    exit(1)

print("=" * 60)
print("  Roboflow 데이터셋 다운로드")
print(f"  Workspace: {WORKSPACE}")
print(f"  Project: {PROJECT}")
print(f"  Version: {VERSION}")
print("=" * 60)

try:
    from roboflow import Roboflow

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("yolov8")

    print(f"\n✅ 다운로드 완료!")
    print(f"📁 데이터셋 경로: {dataset.location}")

    # data.yaml 경로 확인
    data_yaml = Path(dataset.location) / "data.yaml"
    if data_yaml.exists():
        print(f"📄 data.yaml: {data_yaml}")
        print("\n다음 단계: python scripts/train_yolo.py")

except ImportError:
    print("❌ roboflow 패키지가 설치되지 않았습니다.")
    print("실행: pip install roboflow python-dotenv")
    exit(1)
except Exception as e:
    print(f"❌ 다운로드 실패: {e}")
    exit(1)
