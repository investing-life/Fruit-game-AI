"""
PPO 에이전트 래퍼 (PPO Agent Wrapper)
stable-baselines3의 PPO를 래핑하여 학습/평가/저장/로드 인터페이스를 제공.
"""
import os
from typing import Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from config.settings import CONFIG


class FruitPPOAgent:
    """후르츠 블라스트 PPO 에이전트."""

    def __init__(self, env, load_path: Optional[str] = None):
        """
        Args:
            env: Gymnasium 환경 인스턴스.
            load_path: 기존 모델 로드 경로 (None이면 새 모델 생성).
        """
        self.env = Monitor(env)
        self.cfg = CONFIG.train

        if load_path and os.path.exists(load_path):
            print(f"[Agent] 기존 모델 로드: {load_path}")
            self.model = PPO.load(load_path, env=self.env)
        else:
            print("[Agent] 새 PPO 모델 생성")
            self.model = PPO(
                policy="MlpPolicy",
                env=self.env,
                learning_rate=self.cfg.learning_rate,
                n_steps=self.cfg.n_steps,
                batch_size=self.cfg.batch_size,
                n_epochs=self.cfg.n_epochs,
                gamma=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
                clip_range=self.cfg.clip_range,
                ent_coef=self.cfg.ent_coef,
                vf_coef=self.cfg.vf_coef,
                max_grad_norm=self.cfg.max_grad_norm,
                tensorboard_log=self.cfg.log_dir,
                verbose=1,
            )

    def train(self, total_timesteps: Optional[int] = None) -> None:
        """
        PPO 학습 실행.

        Args:
            total_timesteps: 총 학습 타임스텝 (None이면 설정값 사용).
        """
        timesteps = total_timesteps or self.cfg.total_timesteps

        # 저장 디렉토리 생성
        os.makedirs(self.cfg.save_dir, exist_ok=True)
        os.makedirs(self.cfg.log_dir, exist_ok=True)

        # 콜백 설정
        checkpoint_cb = CheckpointCallback(
            save_freq=self.cfg.save_freq,
            save_path=self.cfg.save_dir,
            name_prefix="ppo_fruit",
        )

        eval_cb = EvalCallback(
            self.env,
            best_model_save_path=os.path.join(self.cfg.save_dir, "best"),
            log_path=os.path.join(self.cfg.log_dir, "eval"),
            eval_freq=self.cfg.eval_freq,
            n_eval_episodes=self.cfg.eval_episodes,
            deterministic=True,
        )

        callbacks = CallbackList([checkpoint_cb, eval_cb])

        print(f"[Agent] PPO 학습 시작 (총 {timesteps:,} 타임스텝)")
        self.model.learn(
            total_timesteps=timesteps,
            callback=callbacks,
            progress_bar=True,
        )
        print("[Agent] 학습 완료")

        # 최종 모델 저장
        final_path = os.path.join(self.cfg.save_dir, "ppo_fruit_final")
        self.model.save(final_path)
        print(f"[Agent] 최종 모델 저장: {final_path}")

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> float:
        """
        관측에 대한 액션 예측.

        Args:
            obs: 관측 벡터.
            deterministic: True이면 결정적 정책, False이면 확률적 정책.

        Returns:
            float: 드롭 X 좌표 (0.0~1.0).
        """
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return float(np.clip(action[0], 0.0, 1.0))

    def save(self, path: str) -> None:
        """모델 저장."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)
        print(f"[Agent] 모델 저장: {path}")

    def load(self, path: str) -> None:
        """모델 로드."""
        self.model = PPO.load(path, env=self.env)
        print(f"[Agent] 모델 로드: {path}")
