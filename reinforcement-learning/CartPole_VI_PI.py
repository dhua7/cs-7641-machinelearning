import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt

def count_state_visits_and_rewards(env, policy, n_iters=100):
    visit_counter = np.zeros(env.observation_space.n, dtype=int)
    episode_rewards = []

    for _ in range(n_iters):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            visit_counter[state] += 1
            action = policy[state]
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

        episode_rewards.append(total_reward)

    return visit_counter, episode_rewards


# Define bin settings to test
bin_setting = [
    (8, 8, 10, 0.05, 0.2)
]

pos_bins, vel_bins, ang_vel_bins, angle_inner_res, angle_outer_res = bin_setting[0]
print(f"\n[Bin Setting] pos={pos_bins}, vel={vel_bins}, ang_vel={ang_vel_bins}, res={angle_inner_res}/{angle_outer_res}")


base_env = gym.make('CartPole-v1', render_mode=None)
cartpole = CartpoleWrapper(base_env,
        position_bins=pos_bins,
        velocity_bins=vel_bins,
        angular_velocity_bins=ang_vel_bins,
        threshold_bins=0.05,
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
vi_visits, vi_rewards = count_state_visits_and_rewards(cartpole, vpi, n_iters=100)

# run PI
start_pi = time.time()
PI_V, PI_V_track, ppi = Planner(cartpole.P).policy_iteration()
end_pi = time.time()
runtime_pi = end_pi - start_pi
print(f"PI (CartPole) runtime: {runtime_pi:.2f}s")

#test policy
PI_test_scores = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=ppi, user_input=False)
print(np.mean(PI_test_scores))
pi_visits, pi_rewards = count_state_visits_and_rewards(cartpole, ppi, n_iters=100)

print(f"VI iterations (CartPole): {len(VI_V_track)}")
print(f"PI iterations (CartPole): {len(PI_V_track)}")

# Plot VI and PI convergence (value function change over time)
plt.figure(figsize=(10, 5))
plt.plot([np.linalg.norm(V) for V in VI_V_track[:30]], label='Value Iteration')
plt.plot([np.linalg.norm(V) for V in PI_V_track[:30]], label='Policy Iteration')
plt.title("CartPole Value Function Convergence VI/PI")
plt.xlabel("Iteration")
plt.ylabel("||V||")
plt.legend()
plt.grid(True)
plt.show()

#plot heatmaps
plt.figure(figsize=(8, 4))
plt.imshow(vi_visits.reshape(1, -1), aspect='auto', cmap='viridis')
plt.colorbar(label='Visit Count')
plt.title("VI Policy - State Visitation Heatmap")
plt.xlabel("State Index")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.imshow(pi_visits.reshape(1, -1), aspect='auto', cmap='plasma')
plt.colorbar(label='Visit Count')
plt.title("PI Policy - State Visitation Heatmap")
plt.xlabel("State Index")
plt.tight_layout()
plt.show()

#plot rewards curve
plt.plot(vi_rewards, label='VI Policy')
plt.plot(pi_rewards, label='PI Policy')
plt.title("Episode Rewards Over Iterations (VI vs PI Policy)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(ppi)
print(vpi)

num_states = len(cartpole.P)

# Convert both policies to arrays
vpi_array = np.array([vpi[s] for s in range(num_states)])
ppi_array = np.array([ppi[s] for s in range(num_states)])

# Compare the two policies
policy_diff = vpi_array != ppi_array
num_differences = np.sum(policy_diff)

print(f"Number of states with different actions: {num_differences} / {num_states}")