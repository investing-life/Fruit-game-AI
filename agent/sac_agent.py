"""
SAC 에이전트 래퍼 (SAC Agent Wrapper)
stable-baselines3의 SAC(Soft Actor-Critic)을 래핑.

PPO(on-policy)와의 차이:
  - Replay buffer: 과거 데이터를 최대 buffer_size까지 보관, 매 스텝 재활용
  - Off-policy: 수집한 데이터를 버리지 않고 수십~수백 번 재사용
  - 실제 디바이스처럼 데이터 수집 비용이 비싼 환경에 적합

재시작 시 연속성:
  - 모델 가중치: CheckpointCallback이 save_freq마다 자동 저장
  - Replay buffer: ReplayBufferSaveCallback이 save_freq마다 별도 저장
  - --resume 플래그 시 모델 + 버퍼 모두 자동 복원
"""
import os
from typing import Optional

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from config.settings import CONFIG

# 리플레이 버퍼 저장 파일명 (save_dir 아래에 위치)
REPLAY_BUFFER_FILENAME = "replay_buffer"


class AlignedCheckpointCallback(BaseCallback):
    """num_timesteps가 save_freq의 배수일 때 체크포인트 저장.
    세션 시작 시점과 무관하게 5000, 10000, 15000... 단위로 저장됨.
    """

    def __init__(self, save_path: str, save_freq: int, name_prefix: str = "sac_fruit",
                 verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        self.name_prefix = name_prefix
        self._last_saved = -1  # 중복 저장 방지

    def _on_training_start(self) -> None:
        # 현재 num_timesteps 기준으로 초기화 → step 1에서 즉시 저장되는 버그 방지
        self._last_saved = self.num_timesteps

    def _on_step(self) -> bool:
        step = self.num_timesteps
        if step // self.save_freq > self._last_saved // self.save_freq:
            self._last_saved = step
            path = os.path.join(self.save_path, f"{self.name_prefix}_{step}_steps")
            self.model.save(path)
            print(f"[Agent] 체크포인트 저장: {path}.zip")
        return True


class PerceptionFilterCallback(BaseCallback):
    """perception_ok=False인 transition을 buffer에서 즉시 제거.

    SB3는 env.step() 직후 buffer.add()를 호출하므로,
    _on_step에서 buf.pos를 1 되돌려 해당 슬롯을 다음 transition이 덮어쓰게 한다.
    게임오버(done=True) transition은 인식 오류와 무관하므로 항상 유지.
    """

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])
        done = self.locals.get("dones", [False])[0]
        if done or infos[0].get("perception_ok", True):
            return True

        buf = self.model.replay_buffer
        if buf is None:
            return True

        if buf.pos > 0:
            buf.pos -= 1
        else:
            buf.pos = buf.buffer_size - 1
            buf.full = False
        print("[Agent] perception mismatch → transition 제거")
        return True


class ReplayBufferSaveCallback(BaseCallback):
    """save_freq 스텝마다 리플레이 버퍼를 디스크에 저장."""

    def __init__(self, save_path: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            try:
                self.model.save_replay_buffer(self.save_path)
                if self.verbose:
                    print(f"[Agent] 리플레이 버퍼 저장: {self.save_path} "
                          f"({self.model.replay_buffer.size():,} transitions)")
            except Exception as e:
                print(f"[Agent] ⚠️ 주기적 버퍼 저장 실패: {e}")
        return True


class FruitSACAgent:
    """후르츠 블라스트 SAC 에이전트."""

    def __init__(self, env, load_path: Optional[str] = None):
        """
        Args:
            env: Gymnasium 환경 인스턴스.
            load_path: 기존 모델 로드 경로 (None이면 새 모델 생성).
                       지정 시 같은 디렉토리의 replay_buffer도 자동 로드.
        """
        self.env = Monitor(env)
        self.cfg = CONFIG.train
        self._replay_buffer_path = os.path.join(self.cfg.save_dir, REPLAY_BUFFER_FILENAME)

        if load_path and (os.path.exists(load_path) or os.path.exists(load_path + ".zip")):
            print(f"[Agent] 기존 모델 로드: {load_path}")
            self.model = SAC.load(load_path, env=self.env,
                                   tensorboard_log=self.cfg.log_dir,
                                   learning_rate=self.cfg.learning_rate,
                                   gradient_steps=self.cfg.gradient_steps)
        else:
            print("[Agent] 새 SAC 모델 생성")
            self.model = SAC(
                policy="MlpPolicy",
                env=self.env,
                buffer_size=self.cfg.buffer_size,
                learning_starts=self.cfg.learning_starts,
                batch_size=self.cfg.batch_size,
                learning_rate=self.cfg.learning_rate,
                gamma=self.cfg.gamma,
                tau=self.cfg.tau,
                ent_coef=self.cfg.ent_coef,
                train_freq=self.cfg.train_freq,
                gradient_steps=self.cfg.gradient_steps,
                tensorboard_log=self.cfg.log_dir,
                verbose=0,
            )

        # 리플레이 버퍼 복원: load_path 지정(resume) 시에만 로드
        buf_file = self._replay_buffer_path + ".pkl"
        if load_path and os.path.exists(buf_file):
            self.model.load_replay_buffer(self._replay_buffer_path)
            print(f"[Agent] 리플레이 버퍼 복원: {self.buffer_current_size:,} transitions "
                  f"({buf_file})")
        else:
            print(f"[Agent] 리플레이 버퍼 새로 시작")

    # ──────────────────────────────────────────
    #  Buffer 상태 프로퍼티
    # ──────────────────────────────────────────
    @property
    def buffer_current_size(self) -> int:
        """현재 리플레이 버퍼에 쌓인 transition 수."""
        if self.model.replay_buffer is None:
            return 0
        return self.model.replay_buffer.size()

    @property
    def buffer_capacity(self) -> int:
        """리플레이 버퍼 최대 용량."""
        return self.model.buffer_size

    @property
    def is_exploring(self) -> bool:
        """True이면 아직 탐색 단계 (학습 미시작)."""
        return self.buffer_current_size < self.cfg.learning_starts

    # ──────────────────────────────────────────
    #  학습
    # ──────────────────────────────────────────
    def train(
        self,
        total_timesteps: Optional[int] = None,
        extra_callbacks: Optional[list] = None,
    ) -> None:
        """
        SAC 학습 실행.

        Args:
            total_timesteps: 총 학습 타임스텝 (None이면 설정값 사용).
            extra_callbacks: 대시보드 콜백 등 추가 콜백 리스트.
        """
        timesteps = total_timesteps or self.cfg.total_timesteps

        os.makedirs(self.cfg.save_dir, exist_ok=True)
        os.makedirs(self.cfg.log_dir, exist_ok=True)

        checkpoint_cb = AlignedCheckpointCallback(
            save_freq=self.cfg.save_freq,
            save_path=self.cfg.save_dir,
            name_prefix="sac_fruit",
        )
        # 리플레이 버퍼도 체크포인트와 같은 주기로 저장
        replay_buf_cb = ReplayBufferSaveCallback(
            save_path=self._replay_buffer_path,
            save_freq=self.cfg.save_freq,
        )
        eval_cb = EvalCallback(
            self.env,
            best_model_save_path=os.path.join(self.cfg.save_dir, "best"),
            log_path=os.path.join(self.cfg.log_dir, "eval"),
            eval_freq=self.cfg.eval_freq,
            n_eval_episodes=self.cfg.eval_episodes,
            deterministic=True,
            verbose=0,
        )

        perception_filter_cb = PerceptionFilterCallback()
        callbacks_list = [checkpoint_cb, replay_buf_cb, eval_cb, perception_filter_cb]
        if extra_callbacks:
            callbacks_list.extend(extra_callbacks)

        buf_size = self.buffer_current_size
        print(f"[Agent] SAC 학습 시작 (총 {timesteps:,} 타임스텝)")
        print(f"[Agent] 버퍼: {buf_size:,} / {self.buffer_capacity:,} | "
              f"탐색 기준: {self.cfg.learning_starts:,} | "
              f"체크포인트: {self.cfg.save_freq:,} 스텝마다")

        self.model.learn(
            total_timesteps=timesteps,
            callback=CallbackList(callbacks_list),
            reset_num_timesteps=False,
            log_interval=1,
        )
        print("[Agent] 학습 완료")

        final_path = os.path.join(self.cfg.save_dir, "sac_fruit_final")
        self.model.save(final_path)
        print(f"[Agent] 최종 모델 저장: {final_path}")
        self._save_replay_buffer()

    # ──────────────────────────────────────────
    #  추론
    # ──────────────────────────────────────────
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> float:
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return float(np.clip(action[0], 0.0, 1.0))

    # ──────────────────────────────────────────
    #  저장 / 로드
    # ──────────────────────────────────────────
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)
        print(f"[Agent] 모델 저장: {path}")
        self._save_replay_buffer()

    def _save_replay_buffer(self) -> bool:
        """리플레이 버퍼 저장. 실패 시 False 반환."""
        buf_path = self._replay_buffer_path + ".pkl"
        try:
            self.model.save_replay_buffer(self._replay_buffer_path)
            size = self.buffer_current_size
            print(f"[Agent] 버퍼 저장: {buf_path} ({size:,} transitions)")
            return True
        except Exception as e:
            print(f"[Agent] ⚠️ save_replay_buffer 실패: {e}")
            # fallback: cloudpickle 직접 저장
            try:
                import pickle
                with open(buf_path, "wb") as f:
                    pickle.dump(self.model.replay_buffer, f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                size = self.buffer_current_size
                print(f"[Agent] 버퍼 저장 (fallback): {buf_path} ({size:,} transitions)")
                return True
            except Exception as e2:
                print(f"[Agent] ⚠️ 버퍼 저장 fallback도 실패: {e2}")
                return False

    def load(self, path: str) -> None:
        self.model = SAC.load(path, env=self.env)
        buf_file = self._replay_buffer_path + ".pkl"
        if os.path.exists(buf_file):
            self.model.load_replay_buffer(self._replay_buffer_path)
        print(f"[Agent] 모델 로드: {path}")
