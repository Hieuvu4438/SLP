# `a4_latent_flow/` — Method 1: A4 Teacher-Aligned Codec + Latent Flow DiT

Baseline and full teacher-guided continuous latent flow matching framework from `docs/proposal11_motion_alignment/`:
- `flow.py`: `LatentStandardizer` (FP64 + group whitening), `MaskAwareLatentBatchNorm`, 10-block 512-D `LatentFlowDiT` (RoPE + cross-attn + adaLN-Zero + anti-leak null CFG), `REPAHeads`, REPA-E two-forward stop-gradient boundary, Euler/Heun/RK4 & endpoint ODE solvers.
- `stages.py`: End-to-end trainers for Codec (Stage 1), Duration (Stage 2), Latent stats (Stage 2.5), Flow F0/F1 (Stage 3A), REPA-E F2 with drift rollback (Stage 3B), and Decoder flow-error fine-tuning (Stage 3C).
- `experiments.py`: All experiment matrix presets (`D`, `A0`–`A7`, `T`, `V`, `J`, `F0`/`F1`/`F2`, `V2_*`).
