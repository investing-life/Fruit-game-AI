"""
전역 설정 (Global Configuration)
모든 모듈이 참조하는 하이퍼파라미터 및 환경 상수를 한곳에서 관리.
"""
from dataclasses import dataclass, field
from typing import Dict


# ──────────────────────────────────────────────
#  디바이스 / ADB 설정
# ──────────────────────────────────────────────
@dataclass
class DeviceConfig:
    """안드로이드 디바이스 관련 설정. (Galaxy S24 SM-S931N 기준)"""
    serial: str = ""                        # ADB 시리얼 (빈 문자열이면 자동 감지)
    screen_width: int = 1080                # 디바이스 화면 가로 해상도 (px)
    screen_height: int = 2340               # 디바이스 화면 세로 해상도 (px) - Galaxy S24

    # ── 게임 영역: 크롭 설정 (정규화 좌표 0.0~1.0 기준) ──
    #  상단 UI 포함 (다음 과일, 점수 등 State로 사용)
    #  하단 과일 선택바 + 광고만 제거
    game_area_x_min: float = 0.0            # 좌측 (전체)
    game_area_x_max: float = 1.0            # 우측 (전체)
    game_area_y_min: float = 0.0            # 상단 (전체 포함)
    game_area_y_max: float = 0.81           # 하단 (선택바 위까지)

    # ── 과일 드롭 설정 ──
    #  터치하면 과일이 해당 X 좌표에서 수직 낙하.
    #  드롭 가능 X, Y 범위 (매크로 방지용 랜덤성 포함)
    drop_x_min: float = 0.10               # 드롭 가능 X 최소 (좌측 벽 안쪽 여유)
    drop_x_max: float = 0.90               # 드롭 가능 X 최대 (우측 벽 안쪽 여유)
    drop_y_min: float = 0.28               # 드롭 가능 Y 최소 (약 650px)
    drop_y_max: float = 0.32               # 드롭 가능 Y 최대 (약 750px)

    # ── 게임오버 라인: 빨간 점선 ──
    gameover_line_y: float = 0.19           # 이 Y 위로 과일이 쌓이면 게임오버

    # ── 물리 시뮬레이션 대기 ──
    action_delay_sec: float = 0.5           # 터치 후 물리 안정 대기 시간 (초)
    stable_check_interval: float = 0.3      # 화면 안정성 체크 간격 (초)
    stable_check_max_wait: float = 6.0      # 최대 대기 시간 (초)
    stable_pixel_threshold: float = 0.003   # 연속 프레임 차이 임계값 (안정 판정) — 엄격하게 낮춤
    stable_consecutive_count: int = 3       # 이 횟수만큼 연속 안정 판정 시 완료로 인정


# ──────────────────────────────────────────────
#  YOLO / Vision 설정
# ──────────────────────────────────────────────
@dataclass
class VisionConfig:
    """YOLO26 모델 및 화면 캡처 관련 설정."""
    model_path: str = "models/yolo_fruit.pt"   # 학습된 YOLO26 모델 경로
    confidence_threshold: float = 0.3          # 검출 신뢰도 임계값
    iou_threshold: float = 0.45                # NMS IoU 임계값
    input_size: int = 640                      # YOLO 입력 이미지 크기
    device: str = "cpu"                        # YOLO 추론 디바이스 ("cpu" | "cuda:0" | "mps")

    # 과일 클래스 정의 (모델 학습 순서와 동일 - 알파벳순 9종)
    num_fruit_classes: int = 9
    fruit_names: Dict[int, str] = field(default_factory=lambda: {
        0: "apple",
        1: "blueberry",
        2: "coconut",
        3: "lemon",
        4: "peach",
        5: "pear",
        6: "persimmon",
        7: "pineapple",
        8: "strawberry",
    })


# ──────────────────────────────────────────────
#  RL 환경 설정
# ──────────────────────────────────────────────
@dataclass
class EnvConfig:
    """강화학습 환경(Gymnasium) 하이퍼파라미터."""
    max_fruits_on_board: int = 32                # 관측 배열에서 지원하는 최대 과일 수
    max_steps_per_episode: int = 500             # 에피소드당 최대 스텝
    fruit_feature_dim: int = 3                   # 과일당 특성 차원 [class, x, y]

    # 보상 가중치
    merge_reward_base: float = 1.0               # 병합 보상 기본 계수
    merge_reward_level_multiplier: float = 2.0   # 병합된 과일 레벨에 곱해지는 계수
    game_over_penalty: float = -100.0            # 게임 오버 패널티
    step_penalty: float = -0.1                   # 매 스텝 소량 패널티
    drop_penalty_near_edge: float = -1.0         # 벽 근처 드롭 패널티

    # 관측 버퍼
    frame_stack: int = 1                         # 프레임 스택 수 (1 = 스택 없음)


# ──────────────────────────────────────────────
#  SAC 학습 설정
# ──────────────────────────────────────────────
@dataclass
class TrainConfig:
    """SAC 학습 하이퍼파라미터 (off-policy, replay buffer 기반)."""
    total_timesteps: int = 500_000               # 총 학습 타임스텝
    learning_rate: float = 1e-4                  # 학습률
    batch_size: int = 256                        # 리플레이 버퍼 샘플링 배치 크기
    gamma: float = 0.99                          # 할인 계수
    tau: float = 0.005                           # target network soft-update 계수
    ent_coef: str = "auto"                       # 엔트로피 계수 (auto = 자동 조정)

    # Replay buffer (off-policy 핵심)
    buffer_size: int = 100_000                   # 리플레이 버퍼 최대 크기
    learning_starts: int = 1_000                 # 이 스텝 이후부터 학습 시작 (탐색 선행)
    train_freq: int = 1                          # 매 스텝마다 학습
    gradient_steps: int = 1                      # 스텝당 gradient update 횟수

    # 저장 경로
    save_dir: str = "models/sac_fruit"           # 모델 저장 디렉토리
    log_dir: str = "logs/tensorboard"            # 텐서보드 로그 디렉토리
    save_freq: int = 1_000                       # 모델 저장 주기 (타임스텝)
    eval_freq: int = 2_500                       # 평가 주기
    eval_episodes: int = 3                       # 평가 에피소드 수


# ──────────────────────────────────────────────
#  통합 설정 객체
# ──────────────────────────────────────────────
@dataclass
class AppConfig:
    """모든 설정을 하나로 묶는 루트 설정."""
    device: DeviceConfig = field(default_factory=DeviceConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# 전역 싱글톤 인스턴스
CONFIG = AppConfig()
