"""
평가 스크립트 (Evaluation Script)
학습된 PPO 에이전트로 게임을 플레이하고 성능을 측정.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import CONFIG
from env.fruit_env import FruitBlastEnv
from agent.ppo_agent import FruitPPOAgent


def parse_args():
    parser = argparse.ArgumentParser(description="후르츠 블라스트 PPO 평가")
    parser.add_argument("--model", type=str, required=True,
                        help="평가할 모델 경로")
    parser.add_argument("--episodes", type=int, default=5,
                        help="평가 에피소드 수")
    parser.add_argument("--device-serial", type=str, default=None,
                        help="ADB 디바이스 시리얼")
    parser.add_argument("--yolo-model", type=str, default=None,
                        help="YOLO 모델 경로")
    parser.add_argument("--render", action="store_true", default=True,
                        help="화면 렌더링 (기본: On)")
    parser.add_argument("--deterministic", action="store_true", default=True,
                        help="결정적 정책 사용 (기본: On)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  후르츠 블라스트 DRL Agent - 평가 모드")
    print("=" * 60)

    # 환경 & 에이전트 생성
    render_mode = "human" if args.render else None
    env = FruitBlastEnv(
        render_mode=render_mode,
        device_serial=args.device_serial,
        yolo_model_path=args.yolo_model,
    )
    agent = FruitPPOAgent(env=env, load_path=args.model)

    # 평가 실행
    episode_rewards = []
    episode_lengths = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0.0
        step = 0
        done = False

        print(f"\n--- 에피소드 {ep + 1}/{args.episodes} ---")
        start_time = time.time()

        while not done:
            action_x = agent.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, info = env.step(
                np.array([action_x], dtype=np.float32)
            )
            total_reward += reward
            step += 1
            done = terminated or truncated

            if args.render:
                env.render()

        elapsed = time.time() - start_time
        episode_rewards.append(total_reward)
        episode_lengths.append(step)

        print(f"  보상: {total_reward:.2f} | 스텝: {step} | 시간: {elapsed:.1f}s")
        print(f"  병합 횟수: {info.get('merge_detected', 0)} | 남은 과일: {info.get('num_fruits', 0)}")

    # 통계 출력
    print("\n" + "=" * 60)
    print("  평가 결과 요약")
    print("=" * 60)
    print(f"  에피소드 수: {args.episodes}")
    print(f"  평균 보상: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  최고 보상: {np.max(episode_rewards):.2f}")
    print(f"  최저 보상: {np.min(episode_rewards):.2f}")
    print(f"  평균 스텝: {np.mean(episode_lengths):.1f}")

    env.close()


if __name__ == "__main__":
    main()
