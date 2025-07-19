# RL assignment

Instructions for Running code:
1.	All codes should be able to run as standalone files as long as all packages are imported
2.	blackjack_VI_PI.py is for running Value and policy iteration on blackjack MDP
    a.	pi_to_plot can be set to ppi or vpi to plot ppi or vpi heatmaps respectively
    b.	n_iters can also be changed to adjust number of episodes to test on
3.	CartPole_VI_PI.py is for running Value and policy iteration on Cartpole MDP
    a.	Values inside tuple for bin_setting can be changed to adjust bin settings
    b.	n_iters can also be changed to adjust number of episodes to test on
4.	Blackjack_SARSA.py is for running SARSA on blackjack environment
    a.	Alpha, gamma, and epsilon lists can be changed to test different combinations of hyperparameters
    b.	n_episodes can be changed to adjust episodes to train on
    c.	n_iters can be changed to adjust episodes to test on
5.	Cartpole_SARSA.py is to run SARSA on cartpole environment and to test different binnings
    a.	Adjust tuples in bin_settings list to test different bin settings
    b.	n_iters can be changed to adjust episodes to test on
6.	Cartpole_SARSA_hyperparameters.py is for testing different hyperparameters with optimal binning settings.
    a.	Alpha, gamma, and epsilon lists can be changed to test different combinations of hyperparameters
    b.	n_episodes can be changed to adjust episodes to test on
