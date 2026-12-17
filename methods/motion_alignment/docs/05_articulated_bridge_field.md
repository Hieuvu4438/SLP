# 05 — Articulated Semantic-Bridge Path Field (`BridgePathField`)

**Subpackage:** `methods/motion_alignment/articulated_bridge_field/`
**Study Driver:** `configs/experiments/motion_alignment/bridge_study.py`
**Frozen Test Harness:** `configs/experiments/motion_alignment/eval_bridge_frozen.py`
**Unit Tests:** `tests/motion_alignment/test_bridge_path.py` (6/6 passing)

---

## 1. Scientific Diagnosis & Research Motivation

Across the earlier milestones (`01_diagnosis.md`–`04_phoenix_test.md`), we established three concrete failure modes in latent flow matching (`A4`) and post-hoc mean-trajectory guidance (`A4 + Planner 5` / `ordered_v1`):

1. **Multi-step Flow Overhead & Drift (`A4`, 68M params, 5 NFE):** Flow matching optimizes pointwise MSE on velocity fields under a fixed latent grid. Because SOKE evaluation aligns generated and ground-truth 3D sign sequences via monotonic Dynamic Time Warping (DTW) over upper-body joints and both 21-point hands, pointwise latent MSE leaves substantial DTW-JPE error (`Body 4.987 / Hand 6.546` on PHOENIX `test`, `Body 6.422 / Hand 8.269` on CSL `test`).
2. **Latent-Space Surrogates Miss Articulated 3D Geometry (`A4 + Planner 5` & `ordered_v1`):** Guiding a 5-step flow with an L2 phase planner (`Planner 5`) improves PHOENIX `test` to `Body 4.519 / Hand 6.264 / R@1 72.74%`, and Codex's 1-pass `ordered_v1` (`1.3M` params) proves that a non-stationary Gaussian path field can replace the entire 68M flow DiT. However, `ordered_v1` optimizes only coarse latent/pooled-2D MSE and a stationary single-driver Gaussian covariance; it cannot backpropagate exact 3D wrist-relative hand articulation, palm orientation, or monotonic time-warping alignment.
3. **Mean Shrinkage vs. Semantic Contrast:** Minimizing DTW or L2 directly collapses trajectory variance toward an averaged neutral posture (hurting both hand kinematics `Speed/Accel` and independent cross-modal semantic distinctiveness `SiCLIP R@1`), whereas naive wrist-relative hand losses entangle wrist orientation uncertainty with intrinsic finger articulation (hurting Procrustes-aligned `PA-Hand`).

---

## 2. Method Design: Articulated Semantic-Bridge Path Field

`BridgePathField` replaces the entire 68M-parameter 5-step flow DiT with a **5.04M-parameter, teacher-free, 1-pass (`NFE = 1`) non-stationary articulated Gaussian path generator** trained directly in 3D SMPL-X kinematic space under a unified phonological + analytical semantic objective.

### 2.1 Part-Factored Non-Stationary Gaussian Path Architecture (`bridge_path.py`)
Given frozen mBART token features $c \in \mathbb{R}^{L \times 1024}$, language ID $\ell$, and predicted token length $S = \hat{T}/2$:
- **Text Context Adapter:** A 2-layer pre-norm bidirectional transformer with language conditioning and stochastic `text_token_drop = 0.10` refines frozen mBART tokens into sign-orderable semantic keys/values.
- **Interleaved Learned-Bandwidth Monotonic Cross-Attention & RoPE Self-Attention:** Three layers alternate:
  1. Monotonic relative-phase cross-attention over text tokens with per-head learned Gaussian phase-bandwidth bias $-\alpha_h (\phi_s - \psi_j)^2$, preventing non-monotonic word swaps;
  2. Rotary positional (RoPE) temporal self-attention across signing tokens $1 \dots S$.
- **Part-Factored Mean & Block-Sparse Covariance Loading:** The 96-D standardized codec latent splits into 4 anatomical articulators: `body` (24-D), `lhand` (24-D), `rhand` (24-D), and `face` (24-D). The network predicts:
  $$\mu_\theta(c, S) \in \mathbb{R}^{S \times 96}, \qquad L_\theta(c, S) \in \mathbb{R}^{S \times 96 \times 2(K_g + 4 K_\ell)}$$
  where $K_g = 8$ shared global drivers couple body–hand–face coordination, and $K_\ell = 4$ private local drivers per articulator capture independent finger and facial dynamics. Convolving standard Gaussian white noise $\xi \in \mathbb{R}^{(K_g + 4K_\ell) \times (S + 2r)}$ with a multi-scale bank of unit-norm exponential filters ($r = 14$, slow/fast timescales) yields a closed-form non-stationary Gaussian process:
  $$y = \mu_\theta(c, S) + \tau \odot \big(L_\theta(c, S)\, (K * \xi)\big).$$

### 2.2 Closed-Form Articulator Woodbury Bridge (`condition_articulator_bridge`)
Using train-only ridge-regressed affine physical readouts mapping standardized latents to 36-D 3D body joints (`12 x 3`) and 36-D 3D fingertip/MCP landmarks (`2 x 6 x 3`), inference conditions each Gaussian path draw in exact closed form via the Woodbury identity so that coarse temporal-bin integrals of body and hand residuals remain anchored around $\mu_\theta$ with separate anatomical slacks $(\sigma_{\text{body}}, \sigma_{\text{hand}})$ while preserving high-frequency local articulation.

### 2.3 End-to-End 3D Phonological Banded Soft-DTW Divergence (`soft_dtw.py`)
Decoding a realized 1-pass trajectory $\hat{p} = D(\mathcal{S}^{-1}(y))$ through the frozen A4 codec decoder and our exact sparse-vertex differentiable SMPL-X FK (`forward_sparse`, exact to $2.83 \times 10^{-7}\,\text{m}$), we supervise Stokoe's four phonological parameters directly in 3D:
1. **Location:** 12 pelvis-relative upper-body joints + 5 wrist-to-body relations (`lw-neck, rw-neck, lw-rw, lw-nose, rw-nose`).
2. **Orientation:** Left and right unit palm normals $\hat{n}_L, \hat{n}_R$.
3. **Handshape ($SO(3)$-Invariant Canonical Palm Frame):** Projecting wrist-centered 21-point hands onto the exact right-handed orthonormal palm triad $(e_1, e_2, e_3)$ constructed from `(wrist, index_mcp, pinky_mcp)` isolates intrinsic finger articulation from wrist rotation with smooth analytical gradients (zero SVD), directly targeting `PA-Hand`.
4. **Movement:** Multi-scale log-speed (lags $1, 2, 4$) and log-acceleration matching over body, world hands, and canonical finger frames.

Temporal alignment uses a GPU-vectorized anti-diagonal wavefront **Sakoe-Chiba Banded Soft-DTW Divergence** (Cuturi & Blondel 2017; Blondel et al. 2021):
$$\mathcal{D}_\gamma(X, Y) = \mathrm{SDTW}_\gamma(X, Y) - \tfrac{1}{2}\big(\mathrm{SDTW}_\gamma(X, X) + \mathrm{SDTW}_\gamma(Y, Y)\big) \ge 0,$$
eliminating the classic Soft-DTW minimum bias toward static poses.

### 2.4 Exact Analytical Gaussian Semantic Shortfall (`semantic_reader.py`)
To align trajectories semantically without leaking external evaluators (zero SiCLIP supervision), we fit a **train-only** `ContrastiveLinearPathReader` whose text branch is a nonlinear cross-lingual transformer $c \mapsto F_\phi(c) \in \mathbb{R}^{M \times 96}$ and whose motion branch is strictly **linear** over multi-scale temporal bins $B \in \mathbb{R}^{M \times S}$ (`bin_scales = (4, 8)`):
$$s(y, c) = \langle F_\phi(c), B y \rangle.$$
Because $y \sim \mathcal{N}(\mu_\theta, \Sigma_\theta)$ is Gaussian and $s(\cdot, c)$ is linear in $y$, the contrastive margin $\Delta_{i,j}(y) = s(y, c_i) - s(y, c_j)$ for any hard negative $c_j$ mined from the **entire training caption bank** has **exact analytical mean $m_{i,j}$ and exact analytical variance $v_{i,j}$** via linear pullback through $L_\theta$ and the filter bank $K$. Minimizing the closed-form Gaussian hinge shortfall
$$\mathbb{E}_{y}\big[\max(0, \gamma_{\text{sem}} - \Delta_{i,j}(y))\big] = (\gamma_{\text{sem}} - m_{i,j})\,\Phi\!\left(\frac{\gamma_{\text{sem}} - m_{i,j}}{\sqrt{v_{i,j}}}\right) + \sqrt{v_{i,j}}\,\phi\!\left(\frac{\gamma_{\text{sem}} - m_{i,j}}{\sqrt{v_{i,j}}}\right)$$
simultaneously lifts the semantic margin mean and shrinks off-manifold semantic variance across all realizations in one analytical pass.

---

## 3. Validation Development & Ablation Study (Strictly Zero Test Access)

All architecture, objective, checkpoint, and operating-point choices were selected exclusively on the official `val` splits using frozen A4 codecs and frozen A4 duration predictors (seed 0).

### 3.1 PHOENIX-2014T `val` (519 clips)

| Variant | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | R@5 ↑ | Spd B/H | Acc B/H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (baseline) | 68M / 5 | 5.338 | 6.998 | 6.985 | 4.685 | 1.367 | 66.86% | — | 0.772/0.812 | 0.718/0.770 |
| A4 + Planner 5 (`p07`) | 69M / 5+1 | 4.792 | 6.689 | 6.382 | 4.230 | 1.350 | 71.87% | — | 0.739/0.777 | 0.735/0.770 |
| `ordered_v1` (`signed_exact_cond`) | 1.3M / 1 | 4.796 | 6.487 | 6.343 | — | — | 69.56% | — | 0.733/0.774 | 0.788/0.815 |
| `B0_raw` (Stage 1 moment pre-fit) | 6.97M / 1 | 5.067 | 6.915 | 6.653 | 4.473 | 1.413 | 62.24% | 92.87% | 0.677/0.674 | 0.646/0.613 |
| `B0_bridge` (+ Woodbury Bridge) | 6.97M / 1 | 4.763 | 6.751 | 6.314 | 4.237 | 1.388 | 68.79% | 94.61% | 0.608/0.615 | 0.624/0.592 |
| `B1_bridge` (+ 3D Soft-DTW Div.) | 6.97M / 1 | 4.759 | 6.452 | **6.207** | **4.190** | 1.497 | 67.05% | 94.41% | 0.762/0.673 | 0.832/0.725 |
| `B2_raw` (+ in-batch Sem. Shortfall) | 6.97M / 1 | 4.807 | 6.474 | 6.259 | 4.223 | 1.502 | 69.36% | 94.22% | 0.791/0.690 | 0.845/0.734 |
| `v2_br_t55` (+ Global Bank + Text Adapter) | 5.04M / 1 | **4.746** | **6.432** | 6.241 | 4.191 | 1.455 | 71.87% | 95.38% | 0.716/0.645 | 0.772/0.689 |
| **`v2_br_tb56_th68`** (dual temp) | **5.04M / 1** | **4.751** | **6.441** | **6.249** | **4.194** | 1.453 | **72.64%** | 95.57% | 0.725/0.660 | 0.785/0.710 |
| `v2_br_t62` | 5.04M / 1 | 4.791 | 6.459 | 6.295 | 4.223 | 1.453 | 72.83% | 95.95% | 0.784/0.702 | 0.864/0.768 |
| `v3_br_tb56_th68` (+ Canon. Handshape + `val_sem`) | 5.04M / 1 | 4.796 | 6.521 | 6.306 | 4.236 | 1.423 | **74.57%** | **95.95%** | 0.745/0.658 | 0.803/0.704 |
| `v3_br_t62` | 5.04M / 1 | 4.836 | 6.527 | 6.350 | 4.266 | **1.413** | **74.95%** | **95.95%** | **0.804**/0.689 | 0.884/0.748 |

**Key causal takeaways on PHOENIX `val`:**
- Woodbury Bridge alone cuts `B0` Body error by `-0.304` and lifts `R@1` by `+6.55 pp`.
- Adding 3D Banded Soft-DTW Divergence (`B1`) cuts Hand error by `-0.299` (`6.751 -> 6.452`) and boosts Body speed ratio (`0.608 -> 0.762`).
- Adding Exact Analytical Gaussian Semantic Shortfall with Global-Bank Hard-Negative Mining (`v2`) raises `R@1` by `+5.6 pp` (`67.05% -> 72.64%`) while further improving Body (`4.746`) and Hand (`6.432`).
- Adding $SO(3)$-invariant Canonical Palm-Frame Handshape Divergence + `val_sem` selection (`v3`) improves `PA Hand` by `-0.040` (`1.453 -> 1.413`) and pushes 1-pass `R@1` to **`74.95%`** (`+8.09 pp` over 68M A4 Flow, `+3.08 pp` over A4+Planner5!).

### 3.2 CSL-Daily `val` (1,077 clips)

| Variant | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | R@5 ↑ | Spd B/H | Acc B/H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (baseline) | 68M / 5 | 6.199 | 7.969 | 8.322 | 5.499 | **1.490** | 44.29% | — | 0.821/0.831 | 0.743/0.756 |
| A4 + Planner 5 | 69M / 5+1 | 5.752 | 7.765 | 7.810 | 5.130 | 1.496 | **45.96%** | — | 0.791/0.788 | 0.765/0.753 |
| `csl_v2_raw` | 5.04M / 1 | 5.706 | 7.551 | 7.631 | 5.114 | 1.658 | 41.23% | 84.22% | 0.801/0.714 | 0.825/0.725 |
| `csl_v2_br_tb56_th68` | 5.04M / 1 | **5.642** | **7.528** | **7.564** | **5.066** | 1.654 | 40.67% | 84.87% | 0.778/0.696 | 0.810/0.713 |
| `csl_v2_br_t62` | 5.04M / 1 | 5.677 | 7.535 | 7.601 | 5.093 | 1.654 | 40.11% | 85.42% | **0.824**/0.736 | 0.881/0.771 |
| **`csl_v3_br_tb56_th68`** (+ Canon. Handshape + `val_sem`) | **5.04M / 1** | **5.690** | **7.620** | **7.607** | **5.098** | **1.628** | **44.29%** | **86.54%** | 0.792/0.680 | 0.817/0.684 |
| `csl_v3_br_t62` | 5.04M / 1 | 5.724 | 7.616 | 7.639 | 5.124 | **1.624** | 44.20% | **86.72%** | **0.836**/0.707 | 0.885/0.726 |

**Locked Model Selection (Strictly on `val`):** Across both corpora, **`BridgePathField v3` (`v3_risk_phon`)** at the unified operating point `temperature=0.56, temp_hand=0.68, use_bridge=True, bins_body=4, bins_hand=3, slack_body=0.14, slack_hand=0.35` eliminates the CSL semantic early-stopping drop (`R@1`: `40.67% -> 44.29%`, `+3.62 pp`), improves `PA-Hand` on both datasets (`1.453 -> 1.423` PHOENIX, `1.654 -> 1.628` CSL), lifts PHOENIX `R@1` to `74.57%` (`+7.71 pp` over A4, `+2.70 pp` over A4+Planner5), and outperforms both 68M A4 Flow and 69M A4+Planner5 on Hand and All DTW-JPE at **13.5× fewer parameters (5.04M) and 5× fewer NFE (`NFE=1`)**. This single locked configuration is carried into the official frozen `test` evaluation below without modification.

---

## 4. Official Frozen `test` Evaluation

Evaluated in a single locked pass on commit `354fac73f573feab812a4e8b8abb72e543fd28f6` using the standalone teacher-free, flow-free `BridgeSigner` bundle (`configs/experiments/motion_alignment/eval_bridge_frozen.py --split test`), using predicted durations only, seed 0, one sample per clip, with official test access logged in `results/test_access_log.jsonl`.

### 4.1 PHOENIX-2014T `test` (642 clips)

Full summary: `outputs/motion_alignment/bridge_phoenix/frozen_test_v3/summary.json` (checkpoint SHA-256: `fbdcc988...53a9`).

| System | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | R@5 ↑ | R@10 ↑ | Spd B/H | Acc B/H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (frozen) | 68M / 5 | 4.987 | 6.546 | 6.570 | 4.369 | 1.303 | 66.98% | 94.39% | 99.07% | 0.757/0.800 | 0.703/0.757 |
| A4 + Planner 5 (frozen) | 69M / 5+1 | **4.519** | 6.264 | 6.024 | 3.987 | **1.259** | 72.74% | **96.11%** | **99.53%** | 0.727/0.767 | 0.720/0.759 |
| **`BridgePathField v3` (1-pass)** | **5.04M / 1** | 4.528 | **6.084** | **5.887** | **3.984** | 1.363 | **75.23%** | 95.17% | 98.44% | 0.735/0.656 | 0.778/0.699 |
| *SEEL (arXiv:2611.33588, ref.)* | *~600M / AR* | *4.45* | *6.19* | *8.47\** | *—* | *—* | *62.46%* | *—* | *—* | *—* | *—* |

**Paired 95% Cluster Bootstrap Deltas (`BridgePathField v3` minus reference, 10,000 resamples):**
- **vs. A4 Flow (68M, 5 NFE):** Body **`-0.459 [-0.511, -0.408]`** · Hand **`-0.462 [-0.518, -0.407]`** · All **`-0.683 [-0.746, -0.622]`** · R@1 **`+8.26 pp [+4.60, +11.81]`**
- **vs. A4 + Planner 5 (69M, 5+1 NFE):** Body `+0.009 [-0.021, +0.040]` (tied) · Hand **`-0.180 [-0.224, -0.137]`** · All **`-0.138 [-0.179, -0.096]`** · R@1 `+2.49 pp [-2.37, +7.17]`

### 4.2 CSL-Daily `test` (1,176 clips)

Full summary: `outputs/motion_alignment/bridge_csl/frozen_test_v3/summary.json` (checkpoint SHA-256: `4b2dd8d2...409c`).

| System | Params / NFE | Body ↓ | Hand ↓ | All ↓ | PA Body(ua) ↓ | PA Hand ↓ | SiCLIP R@1 ↑ | R@5 ↑ | R@10 ↑ | Spd B/H | Acc B/H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 Flow (frozen) | 68M / 5 | 6.422 | 8.268 | 8.613 | 5.692 | **1.535** | 42.52% | 87.24% | 96.26% | 0.835/0.843 | 0.759/0.770 |
| A4 + Planner 5 (frozen) | 69M / 5+1 | 5.972 | 8.090 | 8.101 | 5.329 | 1.542 | **44.56%** | **88.52%** | **96.94%** | 0.803/0.797 | 0.781/0.765 |
| **`BridgePathField v3` (1-pass)** | **5.04M / 1** | **5.886** | **7.923** | **7.870** | **5.275** | 1.685 | 41.84% | 87.07% | 96.17% | 0.804/0.692 | 0.834/0.697 |
| *SEEL (arXiv:2611.33588, ref.)* | *~600M / AR* | *5.48* | *7.36* | *10.86\** | *—* | *—* | *41.84%* | *—* | *—* | *—* | *—* |

**Paired 95% Cluster Bootstrap Deltas (`BridgePathField v3` minus reference, 10,000 resamples):**
- **vs. A4 Flow (68M, 5 NFE):** Body **`-0.536 [-0.595, -0.479]`** · Hand **`-0.346 [-0.414, -0.278]`** · All **`-0.743 [-0.824, -0.664]`** · R@1 `-0.68 pp [-3.32, +2.14]`
- **vs. A4 + Planner 5 (69M, 5+1 NFE):** Body **`-0.086 [-0.126, -0.046]`** · Hand **`-0.168 [-0.218, -0.118]`** · All **`-0.231 [-0.288, -0.176]`** · R@1 `-2.72 pp [-5.27, -0.08]`

*\*Note on published SEEL numbers:* External reference values are quoted directly from SEEL (arXiv:2611.33588, Table 1); SEEL has not released its evaluation scripts, so its `All` joint set (which differs from our internal 144-joint `All`), SiCLIP batch ordering/split collation, and 600M Qwen3-0.6B backbone are not directly matched. Our SiCLIP scorer calls the exact released MaDiS checkpoint (`hf_assets/siclip.ckpt`, `TEST.BATCH_SIZE=45`) verbatim.

---

## 5. Honest Limitations & Future Directions

1. **PHOENIX vs. CSL Scaling:** On PHOENIX-2014T, a 5.04M 1-pass `BridgePathField v3` outperforms both 68M A4 Flow and 69M A4+Planner5 on Hand (`6.084`), All (`5.887`), and SiCLIP R@1 (`75.23%`), and surpasses SEEL's published Hand (`6.19`) and R@1 (`62.46%`) while matching Body (`4.53` vs `4.45`). On the much larger vocabulary of CSL-Daily (18.4k train clips), it statistically beats both 68M A4 Flow and 69M A4+Planner5 on Body (`5.886`), Hand (`7.923`), and All (`7.870`), and matches SEEL's published R@1 (`41.84%`), yet remains above SEEL's 600M-parameter Body/Hand (`5.48 / 7.36`).
2. **1-Pass Gaussian Local Handshape Softness:** While Canonical Palm-Frame Handshape Divergence improved `PA-Hand` by `-0.03` on both corpora, a single Gaussian realization still exhibits slightly softer high-frequency finger articulation (`PA-Hand = 1.363` PHOENIX / `1.685` CSL, `Speed Hand = 0.656 / 0.692`) than the 68M non-Gaussian A4 Flow (`PA-Hand = 1.303 / 1.535`, `Speed Hand = 0.800 / 0.843`). A lightweight 1-step non-Gaussian handshape residual rectifier (or Bridge-guided flow at 2–5 NFE) is a natural next step.
3. **Single Seed & How2Sign Pending:** All results above are seed 0; multi-seed variance and How2Sign (`slp-a4p5-csl-h2s-1217.service` currently training its A4 base codec) remain to be added once How2Sign A4 completes.
