import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt

base_env = gym.make('Blackjack-v1', render_mode=None)
blackjack = BlackjackWrapper(base_env)


# SARSA
Q, V, pi, Q_track, pi_track, rewards = RL(blackjack).sarsa()

#test policy
test_scores = TestEnv.test_env(env=blackjack, n_iters=100, render=False, pi=pi, user_input=False)
print(np.mean(test_scores))

plt.plot(rewards)
plt.title("SARSA Episode Rewards During Training")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)
plt.show()