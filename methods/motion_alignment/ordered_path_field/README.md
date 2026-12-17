# `ordered_path_field/` — Method 3: 1-Pass Ordered PathField (v1)

First-generation single-pass Gaussian Path Field (`PathField`, 1.3M params) over frozen A4 latent trajectories with fixed multi-scale even/odd filter banks, linear Ridge semantic margin pullback, and closed-form coarse noise conditioning:
- `ordered_path.py`: `filters()`, `filter_covariance()`, `drive()`, `lag_moment()`, `directed()`, `PathField`, `fit_readout()`, `path_objective()`.
- `semantic_path.py`: `analysis()`, `pullback()`, `score_law()`, `expected_shortfall()`, `lexical_loss()`, `condition_noise()`.
- `inference.py`: Standalone teacher-free, flow-free `OrderedSigner` & `pack()`.
