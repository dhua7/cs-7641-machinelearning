import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time

base_env = gym.make('Blackjack-v1', render_mode=None)
blackjack = BlackjackWrapper(base_env)

# run VI
start = time.time()
VI_V, VI_V_track, vpi = Planner(blackjack.P).value_iteration()
end = time.time()
print(f"VI (Blackjack) runtime: {end - start:.2f}s")

#test policy
VI_test_scores = TestEnv.test_env(env=blackjack, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(VI_test_scores))


# run PI
start = time.time()
PI_V, PI_V_track, ppi = Planner(blackjack.P).policy_iteration()
end = time.time()
print(f"PI (Blackjack) runtime: {end - start:.2f}s")

#test policy
PI_test_scores = TestEnv.test_env(env=blackjack, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(PI_test_scores))

print(f"VI iterations (Blackjack): {len(VI_V_track)}")
print(f"PI iterations (Blackjack): {len(PI_V_track)}")