import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt

base_env = gym.make('CartPole-v1', render_mode=None)
cartpole = CartpoleWrapper(base_env)

# Q-learning
Q, V, pi, Q_track, pi_track, rewards = RL(cartpole).sarsa()

#SARSA
test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=pi, user_input=False)
print(np.mean(test_scores))

plt.plot(rewards)
plt.title("SARSA Episode Rewards During Training")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)
plt.show()