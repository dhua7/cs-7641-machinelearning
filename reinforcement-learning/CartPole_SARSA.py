import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.envs.cartpole_wrapper import DiscretizedCartPole
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt

bin_settings = [
    (4, 4, 6, 0.1, 0.3),
    (6, 6, 8, 0.1, 0.3),
    (8, 8, 10, 0.05, 0.2)
]

sarsa_results_discretized = []

for i, setting in enumerate(bin_settings):

    print(f"\n[Setting {i+1}] Testing bins: pos={setting[0]}, vel={setting[1]}, ang_vel={setting[2]}, angle_res={setting[3:]}")

    base_env = gym.make('CartPole-v1', render_mode=None)
    pos_bins, vel_bins, ang_vel_bins, angle_inner_res, angular_outer_res = setting
    base_env_discretized = CartpoleWrapper(base_env,
                            position_bins=pos_bins,
                            velocity_bins=vel_bins,
                            angular_velocity_bins=ang_vel_bins,
                            threshold_bins=0.5,
                            angular_center_resolution=angle_inner_res,
                            angular_outer_resolution=angular_outer_res)
    


    # SARSA learning
    rl_discretized = RL(base_env_discretized)
    Q_discretized, V_discretized, pi_discretized, Q_track_discretized, pi_track_discretized, rewards_discretized = rl_discretized.sarsa()
    
    # Create dpole for evaluation
    dpole = DiscretizedCartPole(
        pos_bins,
        vel_bins,
        ang_vel_bins,
        angle_inner_res,
        angular_outer_res,
        0.5
    )


    # Evaluate learned policy
    test_scores_discretized = TestEnv.test_env(env=base_env_discretized, n_iters=100, render=False, pi=pi_discretized, user_input=False)
    avg_score_discretized = np.mean(test_scores_discretized)
    print(f"Avg test reward after discretization and SARSA: {avg_score_discretized:.2f}")

    # Store results
    sarsa_results_discretized.append({
        'setting': setting,
        'avg_score': avg_score_discretized,
        'rewards': rewards_discretized,
        'state_space': dpole.state_space
    })

    # Plot learning curve
    plt.figure(figsize=(6, 3))
    plt.plot(rewards_discretized)
    plt.title(f"SARSA Learning Curve - Setting {i+1}")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    state_spaces = [result['state_space'] for result in sarsa_results_discretized]

    avg_rewards = [result['avg_score'] for result in sarsa_results_discretized]

plt.figure(figsize=(6, 4))
plt.plot(state_spaces, avg_rewards, marker='o')
plt.title("State Space Size vs. Average Reward")
plt.xlabel("Number of Discrete States")
plt.ylabel("Average Reward")
plt.grid(True)
plt.tight_layout()
plt.show()

    
# Show best setting
best = max(sarsa_results_discretized, key=lambda r: r['avg_score'])
print(f"\n Best SARSA setting: {best['setting']} | Avg Reward: {best['avg_score']:.2f} | State Space: {best['state_space']}")



###### continuous ###################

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
