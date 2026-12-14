import json

import gymnasium as gym
import numpy as np

import waremax_gym  # registers the Waremax/* environment IDs

env = gym.make("Waremax/StandardTight-v0")  # reward_mode="routed" by default
rng = np.random.default_rng(0)

obs, info = env.reset(seed=1000)
episode_return, decisions = 0.0, 0
terminated = truncated = False
while not (terminated or truncated):
    # Only rows flagged in the mask are real candidate robots.
    valid_actions = np.flatnonzero(obs["action_mask"])
    action = int(rng.choice(valid_actions))  # a masked-random policy
    obs, reward, terminated, truncated, info = env.step(action)
    episode_return += reward
    decisions += 1

# The final step's info carries the end-of-shift KPIs.
print(f"{decisions} decisions over {info['sim_time_s']:.0f} simulated seconds, "
      f"return {episode_return:.2f}")
print(f"masked-random: on-time {info['on_time_rate']:.1%}, "
      f"service level {info['service_level']:.1%}, "
      f"{info['orders_completed']} orders completed")

# The same scenario and seed under a built-in heuristic, for comparison.
report = json.loads(waremax_gym.run_baseline(
    "round_robin", seed=1000, **waremax_gym.scenario_kwargs("StandardTight")))
print(f"round_robin:   on-time {1 - report['sla']['sla_miss_rate']:.1%}, "
      f"{report['orders_completed']} orders completed")
