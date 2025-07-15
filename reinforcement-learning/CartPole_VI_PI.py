import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time

# Define bin settings to test
bin_setting = [
    (4, 4, 6, 0.1, 0.3)
]

pos_bins, vel_bins, ang_vel_bins, angle_inner_res, angle_outer_res = bin_setting[0]
print(f"\n[Bin Setting] pos={pos_bins}, vel={vel_bins}, ang_vel={ang_vel_bins}, res={angle_inner_res}/{angle_outer_res}")


base_env = gym.make('CartPole-v1', render_mode=None)
cartpole = CartpoleWrapper(base_env,
        position_bins=pos_bins,
        velocity_bins=vel_bins,
        angular_velocity_bins=ang_vel_bins,
        threshold_bins=0.5,
        angular_center_resolution=angle_inner_res,
        angular_outer_resolution=angle_outer_res)

# run VI
start_vi = time.time()
VI_V, VI_V_track, vpi = Planner(cartpole.P).value_iteration()
end_vi = time.time()
runtime_vi = end_vi - start_vi
print(f"VI (CartPole) runtime: {runtime_vi:.2f}s")


#test policy
VI_test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(VI_test_scores))


# run PI
start_pi = time.time()
PI_V, PI_V_track, ppi = Planner(cartpole.P).policy_iteration()
end_pi = time.time()
runtime_pi = end_pi - start_pi
print(f"PI (CartPole) runtime: {runtime_pi:.2f}s")

#test policy
PI_test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=vpi, user_input=False)
print(np.mean(PI_test_scores))

print(f"VI iterations (CartPole): {len(VI_V_track)}")
print(f"PI iterations (CartPole): {len(PI_V_track)}")

