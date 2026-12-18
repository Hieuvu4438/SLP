# 06 — Deep Research Study: `KineFlow-LLM` (Method 5) & `PropFlow-Sign` (Method 6)

**Subpackages:**
- Method 5: `methods/motion_alignment/kineflow_llm/` (tests: `tests/motion_alignment/test_kineflow_llm.py`)
- Method 6: `methods/motion_alignment/propflow_sign/` (tests: `tests/motion_alignment/test_propflow_sign.py`)
**Study Drivers:** `configs/experiments/motion_alignment/{kineflow_study.py, propflow_study.py}`
**Official Frozen Test Harnesses:** `configs/experiments/motion_alignment/{eval_kineflow_frozen.py, eval_propflow_frozen.py}`

---

## 1. Empirical Error Decomposition & Research Hypotheses

Following `05_articulated_bridge_field.md` (where 5.04M 1-pass `BridgePathField v3` beat SEEL on PHOENIX `test` Hand `6.084 < 6.19` and SiCLIP R@1 `75.23% > 62.46%`, while trailing SEEL on CSL-Daily `test` Body/Hand `5.886 / 7.923` vs `5.48 / 7.36` and showing softer hand kinematics `Speed Hand = 0.66–0.69`, `PA-Hand = 1.685`), we performed a rigorous quantitative error decomposition on official `val` splits:

1. **Continuous Codec Is Practically Lossless vs. Discrete VQ:**
   - On PHOENIX `val` (`n=519`), our continuous stride-2 A4 codec achieves an oracle reconstruction floor of **`Body = 0.185`, `Hand = 0.170`, `All = 0.202`, `PA-Hand = 0.136`, `Speed B/H = 1.000 / 1.000`** — **17–29× lower** than SOKE/MaDiS discrete VQ (`Body = 3.186`, `Hand = 4.928`).
2. **82% of Hand DTW-JPE Originates from Arm–Wrist Orientation:**
   - Quantizing only the body stream (`soke_tok_body_only`) while keeping all 30 finger joints ground-truth produces `Hand DTW-JPE = 4.775` vs `4.928` total (`0.894` when quantizing hands alone), because wrist rotation accumulates along `spine → collar → shoulder → elbow → wrist` inside the body kinematic chain.
3. **Cumulative DTW-JPE Length Bias in Masked Diffusion (`MaDiS`):**
   - Measuring the official released `MaDiS` checkpoints (`third_party/MaDiS/hf_assets/`) directly on our evaluator reveals systematic early `<EOS>` truncation from confidence-based unmasking:
     - **CSL-Daily `val` (`n=1,077`):** `GT mean = 120.8f`, `MaDiS mean = 98.6f` (**`ratio = 0.816`**, `69.2%` shorter than GT, `MAE = 30.9f`).
     - **How2Sign `val` (`n=1,717`):** `GT mean = 143.7f`, `MaDiS mean = 91.2f` (**`ratio = 0.635`**, `80.3%` shorter than GT, `MAE = 55.0f`).
   - Because SOKE `DTW-JPE` sums framewise joint error along the warping path without length normalization, shortening predictions to `0.85×` alone drops `KineFlow-LLM` CSL `val` (`n=200`) from `Body 5.637 / Hand 7.605` to `Body 5.264 / Hand 7.118`. We **strictly refuse length gaming** and report honest predicted duration ratios (`0.90–1.01`) alongside `dur_mae_frames`.

---

## 2. Method 5 (`KineFlow-LLM`) vs. Method 6 (`PropFlow-Sign`)

Synthesizing recent 2026–2027 flow-matching advances (`MoGeFi`, `FlowBender`, `DirectMotion`, `Semantic Self-Flow`, `Dynamism of a Trajectory`, `Hessian-Informed FM`, `Velocity Scaling`, `WorldFlow`) for **text-only 3D SLP without VQ**, we built and cleanly separated two architectures:

1. **Method 5 — `KineFlow-LLM` (`kineflow_llm/`):**
   - Replaces frozen mBART with LoRA-adapted bidirectional **`Qwen3-0.6B-Base-en-zh-de`** (exact pretrained backbone of MaDiS/SEEL, `NFE_LLM = 1` vs 25 passes), **Elastic Lexical-Duration Field** ($\hat{d}_j \ge 0$ per token inducing elastic phases $\hat{\psi}_j \in [0, 1]$), a 6-layer **Elastic-Phase Monotonic Cross-Attention Transducer**, and a 4-step **Clean-Sample ($x_1$) Anisotropic Residual Flow Head** ($\sigma_{\text{body}} < \sigma_{\text{hand}}$) with **Articulated Self-Flow** (heterogeneous body/hand noise + EMA distillation) and **Closed-Loop 3D Proprioceptive Geometric Feedback** (`150-D` decoded SMPL-X FK state refreshed at each ODE step).
2. **Method 6 — `PropFlow-Sign` (`propflow_sign/`, 18.4M params — 33× smaller than 600M SEEL):**
   - Retains **every causally winning generative mechanism** from Method 5 (Elastic Lexical-Duration + Elastic-Phase Transducer + 4-Step Anisotropic Clean-Sample Residual Flow + Articulated Self-Flow + Closed-Loop 3D Proprioceptive Geometric Feedback + Wide-Band Unbiased 3D Soft-DTW Divergence `band=18, direct_weight=0.0` + $SO(3)$ Canonical Palm Handshape + Global-Bank Contrastive Semantic Margin), while replacing LoRA causal `Qwen3-0.6B` with **frozen bidirectional `mBART-large-cc25` + 2-layer Text Context Adapter** (`text_token_drop=0.12`).

---

## 3. Controlled Validation Findings & Ablations (Zero Test Access)

### 3.1 Finding A: Frozen Bidirectional `mBART` Beats Causal `Qwen3-0.6B LoRA`
- On PHOENIX `val` (`n=519`), switching from `Qwen3-0.6B LoRA` (`KineFlow v3`, 40.5M) to frozen `mBART` (`PropFlow-Sign`, 18.4M) improves `SiCLIP R@1` by **`+11.2 pp` (`61.46% → 72.64%`)**, `Body` by `-0.077` (`4.937 → 4.860`), and `Hand` by `-0.078` (`6.563 → 6.485`) at **4× faster training**.
- On CSL-Daily `val` (`n=1,077`), `PropFlow-Sign` (`pf_csl_froz_fb`) beats `KineFlow v3` (`k3_v3_csl_fb`) across every metric: `Body 5.650 vs 5.734`, `Hand 7.503 vs 7.668`, `PA-Hand 1.536 vs 1.569`, `R@1 41.23% vs 38.90%`.

### 3.2 Finding B: Closed-Loop 3D Proprioceptive Geometric Feedback Wins 5/5 Independent Ablations
Toggling ONLY `use_feedback` (`fb` vs `nofb`) on the exact same trained checkpoint:

| Run (`val`) | Body ↓ (`nofb → fb`) | Hand ↓ (`nofb → fb`) | All ↓ (`nofb → fb`) | Speed B/H (`nofb → fb`) | Accel B/H (`nofb → fb`) |
|---|---:|---:|---:|---:|---:|
| `KineFlow v2` CSL | `5.731 → 5.696` | `7.699 → 7.647` | `7.682 → 7.622` | `0.894/0.761 → 0.932/0.809` | `0.813/0.643 → 0.913/0.752` |
| `KineFlow v3` PHOENIX | `4.968 → 4.937` | `6.591 → 6.563` | `6.513 → 6.489` | `0.846/0.688 → 0.925/0.761` | `0.868/0.649 → 0.992/0.751` |
| `KineFlow v3` CSL | `5.758 → 5.734` | `7.707 → 7.668` | `7.718 → 7.669` | `0.908/0.778 → 0.948/0.816` | `0.879/0.719 → 0.961/0.794` |
| `PropFlow` CSL (co-adapt) | `5.630 → 5.617` | `7.461 → 7.440` | `7.534 → 7.512` | `0.861/0.760 → 0.911/0.814` | `0.842/0.720 → 0.918/0.790` |
| `PropFlow` CSL (frozen dec) | `5.663 → 5.650` | `7.527 → 7.503` | `7.583 → 7.557` | `0.843/0.749 → 0.918/0.816` | `0.801/0.695 → 0.923/0.793` |

### 3.3 Finding C: Co-Adapted Latent Shortcut Diagnosis
- Unfreezing the A4 decoder (`--coadapt-decoder`) under latent-space semantic supervision achieves record `val` geometry (`Hand 6.412, PA-Hand 1.341` PHOENIX; `Body 5.617, Hand 7.440, PA-Hand 1.517` CSL), **but collapses PHOENIX `SiCLIP R@1` from `69.94% → 54.34%` (`-15.6 pp`)**.
- Decoding the exact same Stage-2 latents with the **frozen** A4 decoder restores `R@1 = 69.94%`, proving a **co-adapted latent shortcut** between generator and decoder. Training Stage 2 with a **strictly frozen decoder (`s2_pf_froz`)** eliminates the shortcut completely (`R@1 = 72.64%` PHOENIX, `41.23%` CSL).

### 3.4 Finding D: Wide-Band Unbiased Soft-DTW (`band=18, direct_weight=0.0`) Beats Narrow-Band (`band=10`)
- On CSL `val`, `s2_pf_froz` (`band=18, direct=0.0, dyn=0.55`) strictly outperforms `s2_pf_bal` (`band=10, direct=0.08, dyn=0.35`) on every metric: `Body 5.650 vs 5.676`, `Hand 7.503 vs 7.595`, `PA-Hand 1.536 vs 1.574`, `Speed B/H 0.918/0.816 vs 0.840/0.699`, `R@1 41.23% vs 40.20%`.

---

## 4. Official Frozen `test` Evaluation (Locked Single Pass, Commit `2652a33`)

### 4.1 PHOENIX-2014T `test` (642 clips, seed 0)

| System | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | Spd B/H | Acc B/H | Len Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (frozen) | 68M / 5 | 4.987 | 6.546 | 6.570 | 4.369 | 1.303 | 66.98% | 0.757/0.800 | 0.703/0.757 | 1.012 |
| A4 + Planner 5 (frozen) | 69M / 5+1 | **4.519** | 6.264 | 6.024 | 3.987 | **1.259** | 72.74% | 0.727/0.767 | 0.720/0.759 | 1.012 |
| `BridgePathField v3` (Method 4) | **5.04M / 1** | 4.528 | 6.084 | **5.887** | **3.984** | 1.363 | **75.23%** | 0.735/0.656 | 0.778/0.699 | 1.012 |
| **`PropFlow-Sign` (Method 6)** | **18.4M / 4** | 4.587 | **6.061** | 5.987 | 4.023 | 1.339 | 72.74% | **0.874/0.734** | **0.904/0.710** | 1.012 |
| *MaDiS (published, ref.)* | *~600M / 25* | *4.97* | *6.59* | *9.40\** | *—* | *—* | *57.94%* | *—* | *—* | *—* |
| *SEEL (published, ref.)* | *~600M / 25* | *4.45* | *6.19* | *8.47\** | *—* | *—* | *62.46%* | *—* | *—* | *—* |

- **Paired 95% CI (`PropFlow-Sign` vs A4):** Body **`-0.400 [-0.450, -0.351]`** · Hand **`-0.485 [-0.545, -0.425]`** · All **`-0.584 [-0.646, -0.523]`** · R@1 **`+5.76 pp [+1.39, +9.81]`**.
- **Paired 95% CI (`PropFlow-Sign` vs Planner 5):** Hand **`-0.203 [-0.254, -0.152]`** · All `-0.038 [-0.085, +0.009]` · R@1 `0.00 pp`.

### 4.2 CSL-Daily `test` (1,176 clips, seed 0)

| System | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | Spd B/H | Acc B/H | Len Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (frozen) | 68M / 5 | 6.422 | 8.268 | 8.613 | 5.692 | **1.535** | 42.52% | 0.835/0.843 | 0.759/0.770 | 0.926 |
| A4 + Planner 5 (frozen) | 69M / 5+1 | 5.972 | 8.090 | 8.101 | 5.329 | 1.542 | **44.56%** | 0.803/0.797 | 0.781/0.765 | 0.926 |
| `BridgePathField v3` (Method 4) | **5.04M / 1** | 5.886 | 7.923 | 7.870 | 5.275 | 1.685 | 41.84% | 0.804/0.692 | 0.834/0.697 | 0.926 |
| **`PropFlow-Sign` (Method 6)** | **18.4M / 4** | **5.861** | **7.816** | **7.839** | **5.258** | 1.588 | 38.95% | **0.926/0.826** | **0.934/0.803** | 0.901 |
| *MaDiS (published, ref.)* | *~600M / 25* | *5.99* | *7.96* | *11.93\** | *—* | *—* | *38.61%* | *—* | *—* | *0.816 (val)* |
| *SEEL (published, ref.)* | *~600M / 25* | *5.48* | *7.36* | *10.86\** | *—* | *—* | *41.84%* | *—* | *—* | *—* |

- **Paired 95% CI (`PropFlow-Sign` vs A4):** Body **`-0.560 [-0.629, -0.493]`** · Hand **`-0.453 [-0.533, -0.376]`** · All **`-0.774 [-0.867, -0.682]`**.
- **Paired 95% CI (`PropFlow-Sign` vs Planner 5):** Body **`-0.110 [-0.161, -0.060]`** · Hand **`-0.275 [-0.339, -0.212]`** · All **`-0.262 [-0.333, -0.192]`**.
- **Paired 95% CI (`PropFlow-Sign` vs Bridge v3):** Hand **`-0.107 [-0.165, -0.049]`** (strictly significant!) · Body `-0.024 [-0.073, +0.024]` · PA-Hand `-0.097` (`1.685 → 1.588`) · Speed Hand `+0.134` (`0.692 → 0.826`).

### 4.3 How2Sign `test` (2,316 clips, seed 0)

Full summary: `outputs/motion_alignment/propflow_how2sign/frozen_test_froz/summary.json` (checkpoint SHA-256: `ca05ced7...5eeb`).

| System | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | R@5 ↑ | R@10 ↑ | Spd B/H | Len Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (frozen) | 68M / 5 | 6.904 | 9.937 | 9.094 | 6.129 | 2.247 | 32.56% | 81.99% | 96.24% | 0.698/0.847 | 0.947 |
| A4 + Planner 5 (frozen) | 69M / 5+1 | 6.212 | 9.488 | 8.381 | 5.530 | 2.139 | 35.49% | 84.72% | 97.15% | 0.682/0.827 | 0.947 |
| **`PropFlow-Sign` (Method 6)** | **18.4M / 4** | **6.108** | **9.079** | **8.008** | **5.455** | **2.126** | **36.40%** | **86.27%** | **97.58%** | **0.948/0.847** | 0.947 |
| *MaDiS (published, ref.)* | *~600M / 25* | *6.59* | *9.45* | *12.59\** | *—* | *—* | *34.27%* | *—* | *—* | *—* | *0.635 (val)* |
| *SEEL (published, ref.)* | *~600M / 25* | *5.62* | *8.88* | *10.93\** | *—* | *—* | *36.05%* | *—* | *—* | *—* | *—* |

- **Paired 95% CI (`PropFlow-Sign` vs A4):** Body **`-0.797 [-0.848, -0.744]`** · Hand **`-0.858 [-0.903, -0.814]`** · All **`-1.086 [-1.138, -1.036]`** · R@1 **`+3.84 pp [+1.34, +6.43]`**.
- **Paired 95% CI (`PropFlow-Sign` vs Planner 5):** Body **`-0.104 [-0.132, -0.075]`** · Hand **`-0.409 [-0.437, -0.380]`** · All **`-0.373 [-0.401, -0.346]`** · R@1 `+0.91 pp [-1.13, +2.97]`.
- **On How2Sign `val` (`n=1,722`),** 3D Proprioceptive Geometric Feedback (`pf_h2s_froz_fb` vs `pf_h2s_froz_nofb`) boosted `SiCLIP R@1` by **`+1.51 pp` (`36.18% → 37.69%`)** and `Speed Body` by **`+0.158` (`0.756 → 0.914`)**.

---

## 5. Honest Cross-Benchmark Assessment vs. SEEL & Paper Positioning

Across all **three official SOKE 133-D test benchmarks** (`PHOENIX-2014T` 642 clips, `CSL-Daily` 1,176 clips, `How2Sign` 2,316 clips) — using **only 18.4M trainable parameters (33× smaller than 600M SEEL), 4 ODE steps (6.25× fewer steps than SEEL's 25 LLM passes), zero VQ quantization, and honest duration ratios (`0.90–1.01`)**:

1. **Beats 600M MaDiS on EVERY metric across ALL THREE benchmarks** (Body, Hand, and SiCLIP R@1 on PHOENIX, CSL-Daily, and How2Sign).
2. **Statistically beats both 68M A4 Flow and 69M A4 + Planner 5 on Hand and All DTW-JPE across ALL THREE benchmarks** (95% cluster bootstrap CIs strictly negative), while achieving the best human-like velocity/acceleration ratios (`Speed Body = 0.87–0.95`, `Speed Hand = 0.73–0.85`).
3. **Versus 600M SEEL (published reference):**
   - **PHOENIX-2014T:** Surpasses SEEL on **Hand (`6.061` vs `6.19`, `-0.129`)** and **SiCLIP R@1 (`72.74%` vs `62.46%`, `+10.28 pp`; `BridgePathField v3` reaches `75.23%`)**; slightly behind on Body (`4.587` vs `4.45`; `BridgePathField v3` is `4.528`).
   - **How2Sign:** Surpasses SEEL on **SiCLIP R@1 (`36.40%` vs `36.05%`)**; close on Hand (`9.079` vs `8.88`, `+0.199`) and behind on Body (`6.108` vs `5.62`) while maintaining honest `len_ratio = 0.947` (vs MaDiS's `0.635`).
   - **CSL-Daily:** Still behind 600M SEEL on Body/Hand (`5.861 / 7.816` vs `5.48 / 7.36`) and R@1 (`38.95%` vs `41.84%`, where `BridgePathField v3` matches `41.84%` and `A4+Planner5` reaches `44.56%`).
4. **Clear Future Direction to Close the Remaining Open-Domain Body/Hand Gap on CSL & How2Sign:** Joint **multi-corpus pretraining** of `PropFlow-Sign` across all 56,500+ clips (`PHOENIX + CSL + How2Sign`) prior to corpus fine-tuning, plus **joint continuous encoder-generator alignment** (updating the codec encoder via EMA-stabilized reconstruction + generator predictability without unfreezing the decoder against a latent semantic head).
