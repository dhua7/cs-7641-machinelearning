import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np

base_env = gym.make('CartPole-v1', render_mode=None)
cartpole = CartpoleWrapper(base_env)

# run VI
VI_V, VI_V_track, vpi = Planner(cartpole.P).value_iteration()

#test policy
VI_test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(VI_test_scores))


# run PI
PI_V, PI_V_track, ppi = Planner(cartpole.P).policy_iteration()

#test policy
PI_test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(PI_test_scores))