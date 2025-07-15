import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.utils.test_env import TestEnv
from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns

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

# Plot VI and PI convergence (value function change over time)
plt.figure(figsize=(10, 5))
plt.plot([np.linalg.norm(V) for V in VI_V_track[:30]], label='Value Iteration')
plt.plot([np.linalg.norm(V) for V in PI_V_track[:30]], label='Policy Iteration')
plt.title("Value Function Convergence")
plt.xlabel("Iteration")
plt.ylabel("||V|| (L2 norm)")
plt.legend()
plt.grid(True)
plt.show()

# Get state list from planner
planner = Planner(blackjack.P)
#state_list = planner.P['states']
state_list = [(player, dealer, ace) 
              for player in range(12, 22)
              for dealer in range(1, 11)
              for ace in [True, False]]

# Use policy from VI or PI
#pi_to_plot = vpi  # or ppi
pi_to_plot = ppi 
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
        policy_usable[i, j] = pi_to_plot[s_idx]
    else:
        policy_no_usable[i, j] = pi_to_plot[s_idx]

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

