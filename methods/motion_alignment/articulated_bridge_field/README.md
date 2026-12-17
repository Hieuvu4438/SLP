# `articulated_bridge_field/` — Method 4: Articulated Semantic-Bridge Path Field (`BridgePathField`)

Principled 1-pass generative framework designed to surpass SEEL SOTA without discrete VQ bottlenecks or slow multi-step ODE rollouts:
- `bridge_path.py`: `BridgePathField` (~5M params: 2-layer Text Context Adapter with token dropout, 3-layer interleaved Learned-Bandwidth Monotonic Cross-Attention + RoPE Self-Attention, 4-part factored mean & full-rank block-sparse loading over 8 global + 4×4 local multi-scale filter drivers) + `condition_articulator_bridge()` (closed-form Woodbury posterior conditioning with separate body/hand slacks).
- `soft_dtw.py`: GPU-vectorized differentiable monotonic **Banded Soft-DTW Divergence** (Cuturi & Blondel 2017; Blondel et al. 2021) directly over all 12 upper-body joints + both 21-point hands + 5 wrist relations + palm normals, with dual-path coupled/per-part weighting and multi-scale log-speed/accel matching.
- `semantic_reader.py`: Train-only **Nonlinear-Text / Linear-Path Contrastive Functional Reader** preserving exact closed-form Gaussian decision-margin shortfall with global train-bank hard-negative mining (zero SiCLIP leakage).
- `inference.py`: Standalone teacher-free, flow-free 1-pass `BridgeSigner` & `pack_bridge_checkpoint()`.
