# `a4_phase_planner/` — Method 2: A4 Flow + PhasePlanner Trajectory Blending

Adds a lightweight conditional-mean trajectory planner (`PhasePlanner`, 1.15M params) with a soft partly-monotonic Gaussian attention prior on half the cross-attention heads, combined with one A4 flow sample via `combine_trajectories(sample, plan, mask, strength=0.7, radius=10)`.

- `planner.py`: `phase()`, `smooth()`, `PhasePlanner`, `combine_trajectories()`.
- Official test results (seed 0, Euler 5 steps):
  - PHOENIX-2014T (642 clips): Body `4.519` (-9.40%), Hand `6.264` (-4.31%), SiCLIP R@1 `72.74%` (+5.76 pp).
  - CSL-Daily (1,176 clips): Body `5.972` (-7.01%), Hand `8.090` (-2.15%), SiCLIP R@1 `44.56%` (+2.04 pp).
