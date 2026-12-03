# 6.7920 RL Final Project

Shared repository for Nathaniel and Mercy's reinforcement learning final project.

## Sections

- `gym_envs/`: Gymnasium baseline adapters.
- `mini_envs/`: MiniGrid and existing MiniWorld environments and adapters.
- `td/`: TD value estimation.
- `q_learning/`: [Tabular policy training and frozen rollout](q_learning/README.md).
- `control/`: Experiment 2, Sarsa(λ) with feedback at critical vs non-critical states (runs, analysis, statistics).
- `prediction/`: Experiment 3, TD(λ) prediction under unreliable (noisy or flipped) rewards.
- `results/`: [Summary tables and statistics for Experiments 2 and 3](results/README.md). Raw runs stay in the git-ignored `outputs/`.
