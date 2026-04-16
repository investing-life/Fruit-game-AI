# 🍉 후르츠 블라스트 DRL Agent

> 안드로이드 모바일 병합 게임(수박 게임)을 자동 플레이하는 심층 강화학습 에이전트

## Architecture

```
Screen Capture (ADB)
       ↓
  YOLO v8 Detection  →  State Vector (normalized)
       ↓
  PPO Agent (SB3)     →  Action (drop X: 0.0~1.0)
       ↓
  ADB Touch Control   →  Device Tap
       ↓
  Physics Wait        →  Next Frame Capture
       ↓
  Reward Calculation   →  Loop
```

## 프로젝트 구조

```
Fruit-game-AI/
├── main.py                    # 메인 파이프라인 (train/play/debug)
├── requirements.txt
├── config/
│   └── settings.py            # 전역 설정 (디바이스, YOLO, RL, PPO)
├── vision/
│   ├── capture.py             # ADB 화면 캡처 + 안정성 감지
│   ├── detector.py            # YOLOv8 과일 객체 감지
│   └── state_parser.py        # Detection → Observation 벡터 변환
├── env/
│   └── fruit_env.py           # Gymnasium 커스텀 환경
├── controller/
│   └── adb_controller.py      # ADB 터치 제어
├── agent/
│   └── ppo_agent.py           # PPO 에이전트 래퍼
├── scripts/
│   ├── train.py               # 학습 스크립트
│   ├── evaluate.py            # 평가 스크립트
│   └── collect_data.py        # YOLO 학습 데이터 수집
├── models/                    # 학습된 모델 저장
└── data/                      # YOLO 학습 데이터
```

## 시작하기

### 1. 환경 설정

```bash
# 가상환경 생성
python -m venv venv
source venv/bin/activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. ADB 연결 확인

```bash
adb devices
# List of devices attached
# XXXXXXXX    device
```

### 3. 실행

```bash
# 디버그 모드 (상태 확인)
python main.py --mode debug

# 학습 모드
python main.py --mode train --timesteps 100000

# 플레이 모드
python main.py --mode play --model models/ppo_fruit/best/best_model
```

## 개발 로드맵

### Phase 1: 데이터 수집 & YOLO 학습
1. `python scripts/collect_data.py` 로 게임 스크린샷 수집
2. CVAT / Roboflow 에서 바운딩 박스 라벨링
3. YOLOv8 커스텀 학습 (`yolo train data=fruit.yaml model=yolov8n.pt`)

### Phase 2: 환경 커스터마이징
1. `state_parser.py` - 현재/다음 과일 UI 영역 감지 구현
2. `fruit_env.py` - 게임 오버 감지 정밀화
3. `settings.py` - 실제 디바이스 해상도/게임 영역 좌표 설정

### Phase 3: PPO 학습
1. 초기 학습: 짧은 에피소드로 기본 정책 학습
2. 보상 함수 튜닝: 병합 보상/패널티 비율 조정
3. 장기 학습: 100K+ 타임스텝 반복

### Phase 4: 성능 최적화
1. 프레임 스택 / LSTM 적용 검토
2. 보상 쉐이핑 (reward shaping) 개선
3. 화면 캡처 속도 최적화 (scrcpy 클라이언트 연동)

## 핵심 설정 (`config/settings.py`)

| 설정 | 설명 | 기본값 |
|------|------|--------|
| `screen_width/height` | 디바이스 해상도 | 1080×2400 |
| `drop_y_normalized` | 과일 드롭 Y 좌표 | 0.18 |
| `action_delay_sec` | 물리 대기 시간 | 1.5초 |
| `max_fruits_on_board` | 최대 관측 과일 수 | 30 |
| `merge_reward_level_multiplier` | 병합 보상 레벨 계수 | 2.0 |
| `game_over_penalty` | 게임 오버 패널티 | -100.0 |

## 라이선스

MIT License
