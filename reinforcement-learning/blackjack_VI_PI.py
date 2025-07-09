import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np

base_env = gym.make('Blackjack-v1', render_mode=None)
blackjack = BlackjackWrapper(base_env)

# run VI
VI_V, VI_V_track, vpi = Planner(blackjack.P).value_iteration()

#test policy
VI_test_scores = TestEnv.test_env(env=blackjack, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(VI_test_scores))


# run PI
PI_V, PI_V_track, ppi = Planner(blackjack.P).policy_iteration()

#test policy
PI_test_scores = TestEnv.test_env(env=blackjack, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(PI_test_scores))