import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt
import itertools
import pandas as pd
import seaborn as sns

base_env = gym.make('Blackjack-v1', render_mode=None)
blackjack = BlackjackWrapper(base_env)

#hyperparameters
alphas   = [0.1, 0.3, 0.5]
gammas   = [0.9, 0.95, 0.99]
epsilons = [0.1, 0.2, 0.3]


# SARSA loop through different hyperparameters
records = []
for alpha, gamma, epsilon in itertools.product(alphas, gammas, epsilons):
    start = time.time()
    # run SARSA for a fixed number of episodes 
    Q, V, pi, Q_track, pi_track, rewards = RL(blackjack).sarsa(
        init_alpha=alpha,
        gamma=gamma,
        init_epsilon=epsilon,
        n_episodes=10000
    )
    train_time = time.time() - start

    # evaluate final policy
    scores = TestEnv.test_env(env=blackjack, n_iters=10000, render=False, pi=pi, user_input=False)
    mean_score = np.mean(scores)

    records.append({
        'alpha': alpha,
        'gamma': gamma,
        'epsilon': epsilon,
        'mean_reward': mean_score,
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

#test policy
plt.plot(rewards)
plt.title("SARSA Episode Rewards During Training")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)
plt.show()

# State list
state_list = [(player, dealer, ace) 
              for player in range(12, 22)
              for dealer in range(1, 11)
              for ace in [True, False]]


# Initialize policy heatmap matrices
policy_usable = np.zeros((10, 10))      # player: 12–21 → 0–9, dealer: 1–10 → 0–9
policy_no_usable = np.zeros((10, 10))

# Fill matrices
for s_idx, state in enumerate(state_list):
    player, dealer, ace = state
    if player < 12 or player > 21:
        continue
    i = player - 12
    j = dealer - 1
    if ace:
        policy_usable[i, j] = pi[s_idx]
    else:
        policy_no_usable[i, j] = pi[s_idx]

# Plot heatmaps
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
sns.heatmap(policy_usable, ax=axs[0], cmap="YlGnBu", cbar=False, xticklabels=range(1, 11), yticklabels=range(12, 22))
axs[0].set_title("Policy (Usable Ace)")
axs[0].set_xlabel("Dealer Showing")
axs[0].set_ylabel("Player Sum")

sns.heatmap(policy_no_usable, ax=axs[1], cmap="YlGnBu", cbar=False, xticklabels=range(1, 11), yticklabels=range(12, 22))
axs[1].set_title("Policy (No Usable Ace)")
axs[1].set_xlabel("Dealer Showing")
axs[1].set_ylabel("Player Sum")

plt.tight_layout()
plt.show()

