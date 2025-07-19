import gymnasium as gym
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.envs.cartpole_wrapper import DiscretizedCartPole
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt
import itertools
import pandas as pd


# Define bin settings to test
bin_setting = [
    (4, 4, 6, 0.1, 0.3)
]

pos_bins, vel_bins, ang_vel_bins, angle_inner_res, angle_outer_res = bin_setting[0]
base_env = gym.make('CartPole-v1', render_mode=None)
cartpole = CartpoleWrapper(base_env,
        position_bins=pos_bins,
        velocity_bins=vel_bins,
        angular_velocity_bins=ang_vel_bins,
        threshold_bins=0.05,
        angular_center_resolution=angle_inner_res,
        angular_outer_resolution=angle_outer_res)

#hyperparameters
alphas   = [0.1, 0.3, 0.5]
gammas   = [0.9, 0.95, 0.99]
epsilons = [0.1, 0.2, 0.3]

# SARSA loop through different hyperparameters
records = []

for alpha, gamma, epsilon in itertools.product(alphas, gammas, epsilons):
    start = time.time()

    # SARSA learning
    rl_discretized = RL(cartpole)
    Q_discretized, V_discretized, pi_discretized, Q_track_discretized, pi_track_discretized, rewards_discretized = rl_discretized.sarsa(init_alpha=alpha,
        gamma=gamma,
        init_epsilon=epsilon,
        n_episodes=10000)
    
    train_time = time.time() - start

    # Create dpole for evaluation
    dpole = DiscretizedCartPole(
        pos_bins,
        vel_bins,
        ang_vel_bins,
        angle_inner_res,
        angle_outer_res,
        0.5
    )


    # Evaluate learned policy
    test_scores_discretized = TestEnv.test_env(env=cartpole, n_iters=100, render=False, pi=pi_discretized, user_input=False)
    avg_score_discretized = np.mean(test_scores_discretized)
    print(f"Avg test reward after discretization and SARSA: {avg_score_discretized:.2f}")

    records.append({
        'alpha': alpha,
        'gamma': gamma,
        'epsilon': epsilon,
        'mean_reward': avg_score_discretized,
        'train_time_s': train_time
    })

    df = pd.DataFrame(records)
print(df)

#plot reward for each combo of hyperparameters
plt.figure(figsize=(10,4))
x = [f"α={r['alpha']},γ={r['gamma']},ε={r['epsilon']}" for _, r in df.iterrows()]
plt.plot(x, df['mean_reward'], marker='o')
plt.xticks(rotation=45, ha='right')
plt.ylabel("Mean Test Reward")
plt.title("SARSA: Mean Reward across Hyperparameter Combos")
plt.grid(True)
plt.tight_layout()

plt.show()

#plot time for each combo of hyperparameters
plt.figure(figsize=(10,4))
plt.plot(x, df['train_time_s'], marker='o')
plt.xticks(rotation=45, ha='right')
plt.ylabel("Training Time (s)")
plt.title("SARSA: Training Time across Hyperparameter Combos")
plt.grid(True)
plt.tight_layout()

plt.show()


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
