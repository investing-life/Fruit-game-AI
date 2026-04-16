"""
학습 상태 JSON 로거 (Training State Logger)
학습 루프에서 매 N 스텝마다 training_state.json에 상태를 기록.
Streamlit 대시보드(monitor/app.py)가 이 파일을 읽어 시각화.

사용법:
    callback = StateLoggerCallback(log_dir="logs")
    agent.train(extra_callbacks=[callback])

    # 별도 터미널에서:
    streamlit run monitor/app.py
"""
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from stable_baselines3.common.callbacks import BaseCallback


STATE_FILENAME = "training_state.json"
HISTORY_FILENAME = "episode_history.json"


# ═══════════════════════════════════════════════════════
#  공유 상태 데이터 구조
# ═══════════════════════════════════════════════════════

@dataclass
class EpisodeRecord:
    episode: int
    score: float
    steps: int
    timestamp: float


@dataclass
class TrainingState:
    # 진행
    total_steps: int = 0
    total_timesteps: int = 500_000

    # Replay buffer
    buffer_size: int = 0
    buffer_capacity: int = 100_000
    learning_starts: int = 1_000

    # 에피소드
    episode_count: int = 0
    current_ep_steps: int = 0
    current_ep_score: float = 0.0

    # SAC 메트릭
    actor_loss: Optional[float] = None
    critic_loss: Optional[float] = None
    ent_coef: Optional[float] = None
    ent_coef_loss: Optional[float] = None

    # 시간
    start_time: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)
    session_start_steps: int = 0   # 현재 세션 시작 시점의 num_timesteps
    phase: str = "exploring"   # "exploring" | "training"

    # 현재 관측 벡터 (obs 뷰어용)
    last_obs: List[float] = field(default_factory=list)


# ═══════════════════════════════════════════════════════
#  SB3 콜백: JSON 파일에 상태 기록
# ═══════════════════════════════════════════════════════

class StateLoggerCallback(BaseCallback):
    """
    매 WRITE_EVERY 스텝마다 training_state.json / episode_history.json 갱신.
    Streamlit 대시보드가 이 파일을 폴링하여 시각화.
    """

    WRITE_EVERY = 1    # 스텝 하나에 수 초씩 걸리므로 매 스텝 기록

    def __init__(self, log_dir: str = "logs", total_timesteps: int = 500_000,
                 resume: bool = False, verbose: int = 0):
        super().__init__(verbose)
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.state_path   = os.path.join(log_dir, STATE_FILENAME)
        self.history_path = os.path.join(log_dir, HISTORY_FILENAME)

        self._state = TrainingState(total_timesteps=total_timesteps)
        self._last_metrics: dict = {}  # dump() 후 초기화되는 name_to_value 캐시

        # resume=True면 기존 히스토리 이어받기, False면 새로 시작
        self._history: List[EpisodeRecord] = (
            self._load_existing_history() if resume else []
        )

    def _load_existing_history(self) -> List[EpisodeRecord]:
        """이전 실행의 에피소드 히스토리를 로드해 이어 쓴다."""
        if not os.path.exists(self.history_path):
            return []
        try:
            with open(self.history_path) as f:
                data = json.load(f)
            records = [EpisodeRecord(**r) for r in data]
            print(f"[Dashboard] 기존 에피소드 히스토리 복원: {len(records)}개")
            return records
        except Exception:
            return []

    def _on_training_start(self) -> None:
        self._state.start_time = time.time()
        self._state.session_start_steps = self.num_timesteps
        self._state.buffer_capacity = self.model.buffer_size
        self._state.learning_starts = self.model.learning_starts
        # 기존 히스토리 기준으로 에피소드 카운트 이어받기
        self._state.episode_count = len(self._history)
        self._write()

    def _on_step(self) -> bool:
        s = self._state
        s.total_steps  = self.num_timesteps
        s.last_update  = time.time()
        s.buffer_size  = (
            self.model.replay_buffer.size()
            if self.model.replay_buffer is not None else 0
        )
        s.phase = "exploring" if self.num_timesteps < s.learning_starts else "training"
        s.current_ep_steps += 1

        # 현재 게임 점수: env에서 직접 읽기 (infos deepcopy 경로 우회)
        try:
            fruit_env = self.model.env.envs[0].env  # DummyVecEnv → Monitor → FruitBlastEnv
            s.current_ep_score = float(fruit_env._current_game_score)
        except Exception:
            pass

        # 에피소드 종료 감지 (SB3 Monitor 래퍼가 info에 'episode' 키 추가)
        for info in self.locals.get("infos", [{}]):
            if "episode" in info:
                game_score = info.get("final_score") or info.get("game_score")
                rec = EpisodeRecord(
                    episode=s.episode_count + 1,
                    score=float(game_score) if game_score else float(info["episode"]["r"]),
                    steps=int(info["episode"]["l"]),
                    timestamp=time.time(),
                )
                self._history.append(rec)
                s.episode_count += 1
                s.current_ep_steps = 0
                s.current_ep_score = 0.0

        # SAC 학습 메트릭 (dump() 후 초기화되므로 값이 있을 때만 캐시 갱신)
        lv = self.model.logger.name_to_value
        for key in ("train/actor_loss", "train/critic_loss", "train/ent_coef", "train/ent_coef_loss"):
            if key in lv:
                self._last_metrics[key] = lv[key]
        s.actor_loss    = self._last_metrics.get("train/actor_loss")
        s.critic_loss   = self._last_metrics.get("train/critic_loss")
        s.ent_coef      = self._last_metrics.get("train/ent_coef")
        s.ent_coef_loss = self._last_metrics.get("train/ent_coef_loss")

        if self.num_timesteps % self.WRITE_EVERY == 0:
            self._write()

        # 현재 obs 기록 (obs 뷰어용)
        new_obs = self.locals.get("new_obs")
        if new_obs is not None:
            s.last_obs = new_obs[0].tolist()

        # TensorBoard SummaryWriter 즉시 flush (기본 120초 버퍼 우회)
        for fmt in self.model.logger.output_formats:
            if hasattr(fmt, "writer"):
                fmt.writer.flush()

        return True

    def _on_training_end(self) -> None:
        self._write()

    def _write(self) -> None:
        """JSON 파일 원자적 쓰기 (tmp → rename)."""
        state_dict = asdict(self._state)
        history_list = [asdict(r) for r in self._history[-500:]]  # 최근 500 에피소드만 유지

        for path, data in [
            (self.state_path,   state_dict),
            (self.history_path, history_list),
        ]:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, path)
