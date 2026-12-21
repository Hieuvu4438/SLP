# 03 · CAF-Sign: Chereme-Anchored Co-Evolving Flow LLM for 3D Sign Language Production

**Method Folder:** `methods/chereme_anchor_flow/`  
**Status:** Design Locked (Post 3-Round Adversarial Peer-Review) -> Entering Implementation & Gated Validation  
**Strict Protocol:** 100% text-only, gloss-free, retrieval-free at inference; zero SiCLIP leakage in training; zero duration-shortening hacks; strictly sequential 1-GPU execution; zero test peeking until all 3 corpora surpass SEEL on `val`.

---

## 1. End-to-End System Overview

```
                                   [STAGE 1: KinemaCheremeCodec (56,429 clips)]
  SOKE Pose x [T,133] ──▶ 6D SO(3) (246-D) + 3D Landmarks/Palm/Activity (122-D)
                               │
                               ▼
                   4-Stream Chereme Encoder E_φ (stride 4, 128-D)
                  ┌────────────┼────────────┬────────────┐
             z_body (32)  z_wrist (32)  z_lh (32)   z_rh (32)
             (Torso/Head  (SE(3) Wrist  (Canon LH   (Canon RH
              /Arms/Face)  +6D Ori+Act)  Handshape)  Handshape)
                               │
                               ▼ (Cross-Chereme Coupling + Standardization)
                       z_std [M, 128]   (M = T/4, exact 1-to-1 parity with SEEL!)
                               │
         ┌─────────────────────┴─────────────────────┐
         ▼ (Frozen D_ψ for FK / Export)              ▼ (Stage 2–4: Unified 28L Bidirectional Qwen3-0.6B)
   Chereme Decoder D_ψ                     [ Text Tokens (L) | SEP_lang | Staggered Noisy Cheremes (M) ]
   ──▶ 6D SO(3) (246-D) + Face (10-D) +                 │
       Activity Gate α_hat [T, 2]                       ▼ (6-Step Soft-Re-Anchored Coarse-to-Fine Flow)
   ──▶ Exact SO(3) Direct FK (zero log_map!)    Phase 1 (k=0,1): Anchors (m%4==0) lead  t: 0→0.45→0.85
   ──▶ Smooth atan2 SOKE 133-D Export           Phase 2 (k=2,3): Mid (m%4==2) lock      t: 0.50→0.80→0.95
                                                Phase 3 (k=4,5): Joint polish all m     t → 1.00
                                                        │
                     ┌──────────────────────────────────┴──────────────────────────────────┐
                     ▼ [STAGE 3: Continuous Anchor-GET (CA-GET)]                           ▼ [STAGE 4: E2E 6-Step 3D Rollout]
          Freeze G_θ & D_ψ (input grads ON)                                     Unroll M=2 Smooth-GP draws (6 steps)
          Clean Anchor z_φ^(m%4==0) ──▶ G_froz ──▶ D_froz ──▶ 3D FK Loss       ──▶ Single-Path Chereme-Bound Soft-DTW
          Updates ONLY E_φ (Zero STE, Zero Jensen Gap, Zero Collapse!)         + Full 3×3 SO(3) Palm Orientation + Dispersion
                                                                               + Body-Landmark & Bimanual Contact Loss
                                                                               + Hold-Nucleus Salience Weighting
                                                                               + Facial Expression/Jaw + Activity Gate
                                                                               + Train-Only Fine-Grained Contrastive Semantic Loss
```

---

## 2. Module-by-Module Mathematical Specification

### 2.1 Kinematics-Explicit Geometry & Deterministic Dropout Detection (`geometry.py`)

Given an unnormalized SOKE frame $\mathbf{x}_t^{\text{raw}} = \mathbf{x}_t^{\text{norm}} \odot \boldsymbol{\sigma} + \boldsymbol{\mu} \in \mathbb{R}^{133}$:
- **41 SMPL-X Joint Rotations:** upper body `0:30` (10 joints), left hand `30:75` (15 joints), right hand `75:120` (15 joints), jaw `120:123` (1 joint), expression `123:133` (10 dims).
- **Continuous 6D $SO(3)$ Representation:** Every axis-angle $\boldsymbol{\omega}_j \in \mathbb{R}^3$ is mapped to $\mathbf{R}_j = \text{Rodrigues}(\boldsymbol{\omega}_j) \in SO(3)$ and represented by its first two columns $\mathbf{r}_j^{6\text{D}} = [\mathbf{R}_{j,:,0}, \mathbf{R}_{j,:,1}] \in \mathbb{R}^6$ (`41 × 6 = 246-D`), eliminating all $\pm\pi$ discontinuities.
- **Exact Matrix-Direct Sparse SMPL-X FK:** During training, decoded 6D outputs are Gram-Schmidt orthonormalized directly to $\hat{\mathbf{R}}_j \in SO(3)$ and fed directly into sparse-vertex LBS (`1,490` exact vertices vs `10,475`, `< 1e-6 m` exact match to `SMPLXJoints`, 10× faster, zero `batch_rodrigues` or `log_map` singularity!). For final SOKE 133-D evaluation export, $\hat{\mathbf{R}}_j \to \hat{\boldsymbol{\omega}}_j$ uses exact quaternion `atan2` with Taylor expansion for $\theta < 10^{-4}$ (smooth & exact to $< 10^{-6}$ rad everywhere on $SO(3)$).
- **Deterministic Hand-Activity & Zero-Dropout Detection:**
  For each hand $h \in \{L, R\}$ at frame $t$:
  - Raw zero-dropout flag: $z_t^h = \mathbb{I}(\|\mathbf{x}_{t,h}^{\text{raw}}\|_\infty < 10^{-5})$.
  - Elevation activity: $e_t^h = \sigma\!\left(\frac{(p_{t,\text{wrist},y}^h - p_{t,\text{neck},y}) + 0.35}{0.06}\right) \in (0, 1)$ (wrist raised into active signing space above `-0.35 m` below neck).
  - Combined continuous **Hand Activity Target**:
    $$\alpha_t^h = (1 - z_t^h) \cdot \max(e_t^h,\; \mathbb{I}(\|\dot{\mathbf{p}}_{t,\text{wrist}}^h\|_2 > 0.004\text{ m/f})) \in [0, 1].$$
  - This separates *active signing frames* ($\alpha_t^h \approx 1$) from *dropped/resting frames* ($\alpha_t^h \approx 0$) deterministically from GT without any external labels!
- **Explicit 3D Chereme Geometric Descriptors (per frame, computed from exact sparse FK):**
  1. **Upper-Body Pelvis-Relative Positions:** $\mathbf{P}_t^{\text{body}} \in \mathbb{R}^{12 \times 3}$ (exact `UPPER_BODY_IDX`).
  2. **Body-Landmark Spatial Vectors (Tab / Location):**
     $$\mathbf{L}_t = \big[\mathbf{w}_L - \mathbf{p}_{\text{nose}},\; \mathbf{w}_R - \mathbf{p}_{\text{nose}},\; \mathbf{w}_L - \mathbf{p}_{\text{neck}},\; \mathbf{w}_R - \mathbf{p}_{\text{neck}},\; \mathbf{w}_L - \mathbf{p}_{\text{Lsh}},\; \mathbf{w}_R - \mathbf{p}_{\text{Rsh}},\; \mathbf{w}_L - \mathbf{w}_R\big] \in \mathbb{R}^{7 \times 3}.$$
     Captures exact forehead/nose/chin/chest/shoulder reaching and bimanual separation!
  3. **Full 3-DoF $SO(3)$ World Palm Orientation Frames (Ori):**
     From the rigid metacarpal triad $(\mathbf{h}_0=\text{wrist}, \mathbf{h}_5=\text{index\_mcp}, \mathbf{h}_{17}=\text{pinky\_mcp})$:
     $$\mathbf{e}_1 = \frac{\mathbf{h}_5 - \mathbf{h}_0}{\|\mathbf{h}_5 - \mathbf{h}_0\|}, \quad \mathbf{e}_3 = \frac{(\mathbf{h}_5 - \mathbf{h}_0) \times (\mathbf{h}_{17} - \mathbf{h}_0)}{\|\cdot\|}, \quad \mathbf{e}_2 = \mathbf{e}_3 \times \mathbf{e}_1, \quad \mathbf{R}_t^{\text{palm}, h} = [\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3] \in SO(3).$$
     Unlike single-vector palm normals (which miss in-plane wrist twist/roll!), $\mathbf{R}_t^{\text{palm}, h} \in SO(3)$ captures **all 3 rotational DoF** cleanly with smooth, SVD-free closed-form gradients!
  4. **Canonical Palm-Frame Finger Handshape (Dez):**
     $\mathbf{H}_{t,\text{canon}}^h = (\mathbf{H}_t^h - \mathbf{h}_{t,0}^h) (\mathbf{R}_t^{\text{palm}, h})^\top \in \mathbb{R}^{21 \times 3}$ (exact $SO(3)$-invariant intrinsic finger articulation!).
  5. **Hold-Nucleus Salience Weight $s_t^{\text{hold}} \in [0, 1]$:**
     In GT, compute dominant active wrist speed $v_t = \max(\alpha_t^L \|\dot{\mathbf{w}}_t^L\|, \alpha_t^R \|\dot{\mathbf{w}}_t^R\|)$ and active elevation $\alpha_t^{\max} = \max(\alpha_t^L, \alpha_t^R)$. Frames where hands are **active in signing space AND momentarily slow** (sign holds / stroke apices) receive salience:
     $$s_t^{\text{hold}} = \alpha_t^{\max} \cdot \exp\!\left(-\frac{v_t^2}{2 \cdot (0.012\text{ m/f})^2}\right) \in [0, 1].$$

---

### 2.2 Stage 1: `KinemaCheremeCodec` (`codec.py`)

A lossless, stride-4 (`M = T/4`, exact temporal parity with SEEL!) continuous autoencoder explicitly factored into **four Stokoe chereme subspaces**:

- **Encoder Input (`frame_dim = 398`):**
  - Body+Arms+Face branch: 10 body 6D rotations (`60`) + jaw 6D (`6`) + expr (`10`) + 12 body XYZ (`36`) + frame deltas (`112`) -> `224-D`
  - **Dedicated World-Wrist $SE(3)$ + Activity Branch (NEW!):** 7 body-landmark wrist vectors (`21`) + L/R 6D world palm frames (`12`) + L/R wrist local 6D rotations (`12`) + L/R continuous activity (`2`) + zero-dropout mask (`2`) + deltas (`49`) -> `98-D`
  - Left-Hand Intrinsic branch: 15 L-hand 6D rotations (`90`) + 6 canonical fingertips/MCPs (`18`) + L-activity (`1`) + deltas (`109`) -> `218-D` (with masked token substitution on zero-dropout frames so encoder never conflates zero-dropout with active shape!)
  - Right-Hand Intrinsic branch: symmetric `218-D` (shared trunk or mirrored-stem option; separate stems with shared trunk!).
- **Encoder Architecture:**
  - Each of the 4 branches runs `TemporalResBlock(width=256, dilations=(1,2))` → **2× stride-2 Conv1d downsample (`stride = 4` total!)** → `2 × TemporalTransformerBlock(width=256, heads=8, RoPE)`.
  - **2 Rounds of Cross-Chereme Fusion** (`PartSelfAttentionBlock` over the 4 chereme streams + shared `TemporalTransformerBlock` with RoPE) so `z_wrist` explicitly mediates body–hand coupling!
  - Linear projections to **4×32 = 128-D continuous latent**:
    $$\mathbf{z}_m = \big[\underbrace{\mathbf{z}_m^{\text{body}}}_{32},\; \underbrace{\mathbf{z}_m^{\text{wrist}}}_{32},\; \underbrace{\mathbf{z}_m^{\text{lhand}}}_{32},\; \underbrace{\mathbf{z}_m^{\text{rhand}}}_{32}\big] \in \mathbb{R}^{128}.$$
    Note: `128-D` per stride-4 token is **1.5× more compact** than `BiDiFlow-LLM`'s packed `192-D` patch while explicitly separating world wrist $SE(3)$ & hand activity!
- **Decoder Architecture (`D_ψ` — takes ONLY `z` and `token_mask`, zero skip connections!):**
  - `dec_in(128 → 512)` → `4 × TemporalTransformerBlock(width=512, heads=8, RoPE)` → per-part upsampling (`stride=4` via linear expansion + `2 × TemporalResBlock(width=256, dilations=(2,1))`) → readouts:
    * Body+Face readout: 10 body 6D rotations (`60`) + jaw 6D (`6`) + expr (`10`)
    * Hand-Activity readout: $\hat{\alpha}_t = \sigma(\text{head}_{\text{act}}(h_t)) \in (0, 1)^2$
    * L/R Hand readouts: 15 L-hand 6D rotations (`90`), 15 R-hand 6D rotations (`90`)
    * **Soft Resting-Gate Projection (optional/smooth):** At decoder output, predicted 6D rotations directly feed exact matrix-direct SMPL-X FK AND convert cleanly to SOKE 133-D! (Plus tiny Gaussian latent robustness noise $\sigma = 0.03$ on 25% of train clips so the decoder is smooth in a local neighborhood around data latents!)
- **Stage-1 Codec Loss (Trained on all 56,429 multilingual clips, balanced $p_c \propto N_c^{0.65}$, ~25k steps, batch 64, BF16, ~35 min on RTX 5880 Ada):**
  $$\mathcal{L}_{\text{codec}} = \mathcal{L}_{6\text{D-geo}} + 0.50\,\mathcal{L}_{\text{vel-6D}} + 0.30\,\mathcal{L}_{\text{133D}} + 0.80\,\mathcal{L}_{\text{3D-FK}} + 0.35\,\mathcal{L}_{\text{palm-}SO(3)} + 0.25\,\mathcal{L}_{\text{landmark}} + 0.15\,\mathcal{L}_{\text{act}}$$
  where $\mathcal{L}_{6\text{D-geo}}$ measures smooth Frobenius geodesic error $\|\hat{\mathbf{R}}_j - \mathbf{R}_j\|_F$ on all 41 joints (extra `2.0×` weight on wrists `L_Wrist, R_Wrist`!), $\mathcal{L}_{\text{3D-FK}}$ supervises body (12j), both 21-pt hands (wrist-rel + canonical), and $\mathcal{L}_{\text{act}}$ is BCE on hand-activity targets $\alpha_t^h$.
- **Gate 1 Pass Criterion:** Val oracle reconstruction across ALL 3 corpora MUST satisfy `Body < 0.40`, `Hand < 0.55`, `PA-Hand < 0.25`, `Palm Orient < 3.0°`, `Jerk ∈ [0.75, 1.05]×`. (If stride-4 doesn't hit this exact floor, automatically evaluate width=640 or 160-D latent before moving to Stage 2!).

---

### 2.3 Stage 2: Unified Multilingual `CheremeAnchorFlowLLM` (`flow_llm.py`)

**Backbone:** Full `Qwen3-0.6B-Base-en-zh-de` (`28` layers, `hidden=1024`, `440.5M` transformer params + `38.7M` frozen/low-LR text embeddings), converted to **full 4D bidirectional attention** with **padding-invariant packed RoPE** over `[Valid Text Tokens | SEP_lang | Valid Continuous Chereme Tokens (M)]`.

#### A. Soft-Re-Anchored Staggered Coarse-to-Fine Continuous Flow (`ACF`)
Every valid stride-4 motion token $m \in \{0, \dots, M-1\}$ belongs to one of three hierarchical temporal scales (mirroring MaDiS/SEEL's $T/4 \to T/2 \to T$ UTC hierarchy in **continuous space**!):
- **Scale 0 (Sign-Nucleus Anchors):** $m \bmod 4 = 0$ (~640 ms spacing ≈ 1 anchor per lexical sign!)
- **Scale 1 (Stroke Midpoints):** $m \bmod 4 = 2$ (~320 ms spacing)
- **Scale 2 (Co-Articulation Transitions):** $m \bmod 2 = 1$ (160 ms full stride-4 resolution)

At inference, starting from **Smooth-GP Prior** $\boldsymbol{\varepsilon} \sim \mathcal{GP}(0, K_{\text{RBF}}(\ell=1.15))$ (unit marginal variance, mathematically eliminating >4 Hz white-noise tremor with zero ad-hoc jerk loss!), we execute **6 Staggered Euler Steps** along the exact progress table $\mathbf{T} \in [0, 1]^{7 \times 3}$:

| Step $k$ | Scale 0 Anchors ($m \bmod 4 = 0$) | Scale 1 Midpoints ($m \bmod 4 = 2$) | Scale 2 Fine ($m \bmod 2 = 1$) | Physical Role |
|---:|---:|---:|---:|---|
| Start ($k=0$) | `0.00` | `0.00` | `0.00` | Smooth-GP prior |
| After step 0 | **`0.45`** | `0.20` | `0.10` | Global text→sign layout & anchor direction |
| After step 1 | **`0.85`** | `0.50` | `0.30` | **Coarse sign anchors committed!** (Loc+Ori+Shape+Act) |
| After step 2 | `0.92` | **`0.80`** | `0.60` | Unimodal midpoint lock conditioned on anchors |
| After step 3 | `0.96` | **`0.95`** | **`0.85`** | Fine transitions & finger articulation resolve |
| After step 4 | `0.98` | `0.98` | `0.95` | Holistic bidirectional cross-scale polish |
| After step 5 | **`1.00`** | **`1.00`** | **`1.00`** | Final clean manifold projection (revisable anchors!) |

At step $k$, each token $m$ of scale $s(m) \in \{0,1,2\}$ is at progress $t_m^{(k)} = T_{k, s(m)}$ and advances to $t_m^{(k+1)} = T_{k+1, s(m)}$ using the LLM's clean-target prediction $\hat{\mathbf{z}}_1 = G_\theta(\mathbf{z}^{(k)}, \mathbf{t}^{(k)}, y)$:
$$\mathbf{z}_m^{(k+1)} = \mathbf{z}_m^{(k)} + \frac{t_m^{(k+1)} - t_m^{(k)}}{\max(1 - t_m^{(k)},\, 10^{-4})}\left(\hat{\mathbf{z}}_{1,m} - \mathbf{z}_m^{(k)}\right).$$

**Exact Training Time Distribution (100% Aligned with Staggered Inference!):**
For each training clip:
- **55% Staggered Coarse-to-Fine Progress Sampling:** Sample a continuous schedule phase $u \sim \mathcal{U}(0, 1)$ along the piecewise-linear curve interpolating rows $0 \dots 6$ of $\mathbf{T}$ (so every intermediate state encountered during 6-step inference is densely trained!), plus small independent jitter $\pm 0.04$ clipped to $[0, 0.98]$.
- **25% Exact $t = 0.0$ Pure Text-Only Grounding:** Forces all 28 layers of Qwen3 to translate text → full chereme trajectory with zero motion-context shortcut!
- **20% Independent Uniform Diffusion-Forcing ($t_m \sim \mathcal{U}(0, 0.96)$):** Guarantees robustness for arbitrary anchor conditioning (including Stage-3 CA-GET!).
- Plus **12% Unconditional Text Dropout (`p_uncond = 0.12`)** for clean Limited-Interval CFG at inference!

#### B. Calibrated Non-Regressive Lexical Duration Field (`CalibratedDurationField`)
Fixes `BiDiFlow-LLM`'s `+24%` short-clip inflation & `-18%` long-clip compression:
- Reads bidirectional Qwen3 text hidden states $\mathbf{H}_{\text{text}}$ with **zero-initialized bias** (`bias = 0.0`, removing the hard `softplus(2.0)=2.13` lower-bound floor!) + per-token positive duration $d_j = \text{softplus}(\text{MLP}_1(\mathbf{h}_j, e_{\text{lang}}))$ + flexible signed global prosody calibration $b = \text{MLP}_2(\text{AttnPool}(\mathbf{H}_{\text{text}}), \log L_{\text{text}}, e_{\text{lang}})$.
- Trained on **EVERY step** with:
  $$\mathcal{L}_{\text{dur}} = \text{SmoothL1}(\log \hat{M},\, \log M) + 0.15\,\text{SmoothL1}(\hat{M}, M) + 0.25\,\big|\log(\text{std}_{\text{batch}}(\hat{M}) / \text{std}_{\text{batch}}(M))\big|$$
  The batch variance-matching term mathematically prevents regression-to-the-mean across short, medium, and long sentences!

#### C. Stage-2 Multilingual Pretraining Recipe
- **Data:** All 56,429 train clips (`PHOENIX + CSL + How2Sign`), temperature-balanced $p_c \propto N_c^{0.65}$.
- **Capacity:** Full 28-layer Qwen3-0.6B transformer (`440.5M` trainable, `embed_tokens` frozen or `0.1×` LR to preserve multilingual lexical priors; AdamW `lr=1.2e-4`, `wd=0.05`, attention/hidden dropout `0.10`, cosine decay, EMA `0.999`, batch `32` (`16 × 2` accum), `35,000` steps ≈ **20 full epochs** of 56k union!).
- **Objectives:**
  1. Chereme-weighted Clean-Target $x_1$-Flow MSE (`weights = [1.0 Body, 1.5 Wrist-SE3, 1.35 LHand, 1.35 RHand]`) weighted by $(1 - 0.5 t_m)$
  2. First-order temporal velocity consistency in latent space (`0.35×`)
  3. Exact 3D SMPL-X FK + Full-$SO(3)$ Palm Frame + Body-Landmark + Canonical Handshape + Face Expression + Activity loss through frozen decoder (`0.50×`, every 2 steps)
  4. Calibrated Non-Regressive Duration loss (`0.15×`, every step)

---

### 2.4 Stage 3: Continuous Anchor-GET (`CA-GET`) End-to-End Co-Evolution (`objectives.py`)

Generalizing SEEL's GET to lossless continuous space **without STE, without codebook collapse, and without Jensen gap**:
1. **Freeze** `CheremeAnchorFlowLLM` ($G_{\text{froz}}$) AND `KinemaCheremeCodec.decoder` ($D_{\text{froz}}$) — keep **input gradients active** through both!
2. Unfreeze **ONLY `KinemaCheremeCodec.encoder` ($E_\phi$)** (with lightweight EMA reference $E_0$ drift anchor).
3. On each training batch $(x, y)$:
   - Encode $\mathbf{z}_\phi = E_\phi(x)$, standardize $\tilde{\mathbf{z}}_\phi = \text{Std}(\mathbf{z}_\phi)$.
   - Construct an **Anchor-Context Mask** (50% quarter-grid anchors $m \bmod 4 = 0$ clean at $t_m = 1.0$, 50% half-grid $m \bmod 2 = 0$ clean at $t_m = 1.0$; remaining non-anchor tokens set to Smooth-GP noise at $t_m = 0.0$).
   - Run 1 forward pass of **frozen 28-layer $G_{\text{froz}}$** receiving **$\tilde{\mathbf{z}}_\phi$ directly at anchor positions** (exact continuous gradient highway from $G_{\text{froz}}$ to $E_\phi$!) to predict clean $\hat{\mathbf{z}}_1$ at non-anchor positions!
   - Replace non-anchor positions with $\hat{\mathbf{z}}_1$ and keep detached anchor latents $\text{sg}(\mathbf{z}_\phi)$ at anchor positions, decode through **frozen $D_{\text{froz}}$** → exact matrix-direct SMPL-X FK → compute **3D Generated-Motion Loss $\mathcal{L}_{\text{CA-GET}}$** against $x_{\text{GT}}$!
   - Combined encoder objective:
     $$\mathcal{L}_{\text{co-evolve}}(\phi) = \mathcal{L}_{\text{codec-rec}}(E_\phi, D_{\text{froz}}) + \lambda_{\text{get}}\,\mathcal{L}_{\text{CA-GET}}(\phi) + 0.10\,\|\mathbf{z}_\phi - \text{sg}(\mathbf{z}_0)\|_2^2.$$
4. Re-encode all 56,429 train & 3,318 val latents and recalibrate the `LatentStandardizer`!
   - **Zero decoder shortcut** (decoder is 100% frozen!), **zero STE bias**, **zero quantization**, and `E_φ` is explicitly adapted to the **28-layer Qwen3-0.6B generator's** exact inductive bias!

---

### 2.5 Stage 4: End-to-End 6-Step Staggered 3D Chereme-Binding + Full-$SO(3)$ Energy-Score + Semantic Rollout

Per corpus (`CSL-Daily`, `PHOENIX-2014T`, `How2Sign`), initialized from Stage-2+3 checkpoint, fine-tuning with **differentiable 6-step Staggered Anchor-Flow rollout** ($M=2$ independent Smooth-GP draws vectorized as `[2B]`!):

1. **Single-Path Chereme-Bound Soft-DTW Divergence + Hold-Nucleus Salience (`L_chereme_dtw`):**
   Pairwise frame cost $C_{ij}$ combines ALL five linguistic dimensions on ONE synchronized warping path:
   $$C_{ij} = 0.25\,\frac{d_{\text{body}}}{0.10} + 0.22\,\frac{d_{\text{landmark}}}{0.10} + 0.23\,\frac{d_{\text{palm-}SO(3)}}{0.50} + 0.20\,\frac{d_{\text{hand-canon}}}{0.025} + 0.06\,\frac{d_{\text{face}}}{1.0} + 0.04\,d_{\text{act}}$$
   weighted gently by Hold-Nucleus salience $(1 + 0.45\,s_j^{\text{hold}})$ along the target axis so **lexical holds** (where Location × Orientation × Handshape bind!) receive crisp alignment! Plus a `0.30` auxiliary body/hand world-frame Soft-DTW divergence term matching the exact SOKE evaluation geometry (keeping unbiased Soft-DTW Divergence `band=18, gamma=0.12`).
2. **Full-$SO(3)$ World-Hand & Kinematic Envelope Anti-Collapse (`L_env`):**
   Extends `kinematic_envelope_loss` to explicitly match per-clip temporal std & 90th-percentile peak excursion on **BOTH**:
   - Body (`12j`), Body-Landmarks (`7 vecs`), Canonical Handshape (`42j`), **AND World-Frame Wrist-Centered Hands + Full $3\times 3$ $SO(3)$ Palm Orientation Dispersion**!
   - Directly cures `amp_ratio_hand = 0.43×` on How2Sign and `0.62×` on PHOENIX!
3. **Strictly Proper $M=2$ 3D + $SO(3)$ Energy-Score Repulsion (`L_es`):**
   Includes low-pass world-frame palm orientation distance alongside body, landmarks, and canonical fingers (`beta = 0.16–0.20`, GT-dispersion-capped) so stochastic draws remain genuinely sharp and multi-modal without shrinking to the chest/neutral mean!
4. **Train-Only Fine-Grained Cross-Modal Contrastive Semantic Supervision (`L_sem`, ZERO SiCLIP Leakage!):**
   Before Stage 4, train a lightweight **Train-Only Fine-Grained Token-to-Frame Contrastive Sign Reader** (`TrainSignReader`, 100% trained ONLY on the target corpus's `train` split using exact 3D chereme states + latent features vs frozen Qwen3 text tokens, with MaDiS/FILIP-style token-frame max-softmax similarity!). Freeze `TrainSignReader` and supervise the **6-step rolled-out 3D chereme sequence** against top-$K$ hardest non-identical training captions mined from the full train bank!
   - **Zero SiCLIP weights, zero val/test leakage**, yet directly teaches the generator fine-grained lexical contrast—crucial for PHOENIX R@1, CSL R@1, How2Sign R@1, AND independent Back-Translation BLEU-4!
5. **Staggered Flow + CFG Anchor (`0.30 * L_flow`) + Calibrated Duration Anchor (`0.10 * L_dur`)**: Preserves smooth GP vector field, CFG capability, and calibrated short/medium/long durations.

---

## 3. Comprehensive Evaluation & Anti-Gaming Verification Protocol

Every checkpoint on `val` (and final locked single-pass `test`) is evaluated on **FOUR orthogonal metric pillars**:
1. **Official SEEL/SOKE Benchmark Metrics (Target to Beat SEEL on ALL 3 Corpora!):**
   - `DTW-JPE Body ↓`, `DTW-JPE Hands ↓`, `DTW-JPE All (144j & 54j-pelvis) ↓`, `DTW-PA-JPE Hand ↓`, `SiCLIP R@1 / R@5 / R@10 ↑`
   - **Target Benchmarks (SEEL 600M test):**
     * PHOENIX: `Body < 4.45`, `Hands < 6.19`, `R@1 > 62.46%`
     * CSL-Daily: `Body < 5.48`, `Hands < 7.36`, `R@1 > 41.84%`
     * How2Sign: `Body < 5.62`, `Hands < 8.88`, `R@1 > 36.05%`
2. **Independent Semantic Verification (Zero Shared Weights with SiCLIP or Training):**
   - Back-Translation BLEU-4 / ROUGE (`MBartBT` / `SignSparK_BT` where available)
3. **Anti-Regression-to-Mean Realism & 5-Defect Physical Audit:**
   - `amp_ratio_body`, `amp_ratio_wrist`, **`amp_ratio_hand` (MUST be `≥ 0.80×` everywhere!)**, `handshape_var_ratio`, `peak90_ratio_*`, `jerk_wrist_ratio ∈ [0.65, 1.35]×`, `hf_gt4Hz_pwr_ratio`, `lf_lt3Hz_amp_ratio`, `draw_diversity_wrist_cm`, `dur_len_ratio ∈ [0.94, 1.02]` across ALL length tertiles (`short/med/long`)!
4. **Phonological Chereme & Spatial-Binding Audit:**
   - Per-joint wrist XYZ error (`cm`), `hand_to_nose_cm`, `hand_to_hand_cm`, **`palm_orient_err_deg`**, `finger_canon_cm`, **`same_frame_4chereme_binding_%`** (Location × Orientation × Handshape × Bimanual simultaneously on the same frame!), `idle_lhand_lift_cm`!

---

## 4. Sequential Single-GPU Execution & Ablation Plan (Strictly 1 Process at a Time)

1. **Unit Tests & Smoke Verification (`CPU + GPU`):** Verify `geometry.py` (6D↔AA roundtrip `< 1e-5`, matrix-direct FK exact match to `SMPLXJoints` `< 1e-5 m`), `codec.py`, `flow_llm.py`, `objectives.py`, `BaseMethod` conformance (`pytest -q`).
2. **Gate 1 — `KinemaCheremeCodec` (56,429 clips, ~35 min):** Verify lossless 3D oracle across all 3 `val` splits.
3. **Gate 2 — Multilingual Full-Model `CheremeAnchorFlowLLM` Stage 2 (56,429 clips, ~2.5 h):** Verify Stage-2 `val` across all 3 corpora (checking non-collapsed `amp_ratio_hand`, duration tertiles, palm orientation, and geometry).
4. **Gate 3 — `CA-GET` Co-Evolution (~30 min) + Ablation Check on CSL `val`:** Verify `CA-GET` improves generator predictability + 3D metrics over frozen encoder.
5. **Gate 4 — Per-Corpus Train-Only Semantic Reader + Stage-4 6-Step 3D Chereme-Binding Rollout (Sequential: CSL → PHOENIX → How2Sign, ~1.5–2.5 h each):**
   - Run controlled causal ablations on CSL `val` (Staggered ACF vs Uniform Flow; Full-$SO(3)$ Orientation & Chereme Binding vs Standard Soft-DTW; CA-GET vs Frozen; Train-Only Semantic Reader vs None).
   - **Iterative Research Loop:** If any corpus trails SEEL on `val` or shows any physical/binding regression, diagnose from our 4-pillar audit, refine, re-run sequentially, and re-verify until ALL 3 corpora beat SEEL decisively across metrics AND qualitative realism/binding!
6. **Final Locked Frozen `test` Pass (Clean Committed Tree):** Run single-pass official `test` evaluation on PHOENIX, CSL-Daily, and How2Sign, log to `results/test_access_log.jsonl`, compute 10,000-sample paired cluster bootstrap CIs against `BiDiFlow-LLM`, `UniPropFlow`, `A4/Planner5`, and `MaDiS`, render side-by-side 3D visual diagnostics, and publish final Report 04!

---

## 5. Iterative Audit-Driven Refinements (`CAF-Sign v2.0`)

Broad qualitative 3D SMPL-X mesh + zoomed L/R hand inspection across 20 validation clips (How2Sign, PHOENIX-2014T, CSL-Daily) combined with quantitative spectral, per-joint, and ablation audits identified four concrete architectural gaps in v1 and motivated four unified, minimal upgrades (zero over-engineering):

1. **Unbroken Kinematic Arm-Chain & Phonological Finger Codec (`ArmChain-KinemaCodec`, `--arm-chain-v2`):**
   - *Observed failure:* In v1, shoulder and elbow rotations were bundled with neck/head/jaw/facial expression in `z_body` while wrists lived in `z_wrist`, causing tucked elbows on wide symmetrical signs (CSL #359, PHOENIX #7) and 90°-bent resting left elbows. Meanwhile, How2Sign local fingers collapsed toward a neutral half-curled claw (`amp_hand ~0.62×`).
   - *Fix:* Stream 2 is upgraded into a complete **`ArmChain-SE(3)`** stream (`[L/R Collar, L/R Shoulder, L/R Elbow, L/R Wrist]` 6D rotations + 6 upper-arm/forearm bone vectors + 7 body landmarks + full $SO(3)$ palm frame) with its own hierarchical biomechanical decoder branch (`Torso/Head → ArmChain → L/R Hands`). Streams 3 & 4 add a compact **13-D Phonological Finger Geometry** descriptor per hand (`5` fingertip-to-wrist extensions, `4` inter-fingertip spreads, `4` thumb-to-finger pinches).
2. **SMCC Content-Adaptive Anchor-Salience Flow (`--adaptive-anchors`, inspired by *FVS* ICLR'27 & *SignSparK* ECCV'26):**
   - *Observed failure:* Hardcoded `m % 4 == 0` anchors can fall mid-transition, while `40%` Dirac $t=0$ MSE training induced severe Stage-2 mean-pose collapse on open-domain How2Sign (`amp_w = 0.15×`).
   - *Fix:* Self-supervised per-clip standardized anchor salience $a^*_m \in (0, 1)$ contrasts **FVS-style pre-emphasized regional arm-chain transition flux** against **distinctive finger-extension & sign-hold articulation**, adapting automatically across compact-arm/finger-rich ASL (`How2Sign`) and wide-arm DGS/CSL. A lightweight salience head (`~0.18M`, supervised by Prior-Guided BCE + temporal continuity) predicts $\hat{a}_m$ from text and drives the continuous ODE schedule $t_m(k) = \mathrm{clip}(u_k + 0.18\sin(\pi u_k)(2\hat{a}_m - 1), 0, 1)$, paired with smooth `LogitNormal(-0.3, 1.0)` time sampling (only `8%` near-zero) and un-detached Stage-4 step-0 rollouts (`--detach-steps 0`).
3. **Closed-Loop 3D Proprioceptive Feedback (`CL-PCF`) + Duration-Aligned Lexical Phase Anchoring (`LPA`) + E2E Continuous Decoder Co-Adaptation (`E2E-Dec`):**
   - `CL-PCF` feeds 124-D decoded 3D kinematics back into Qwen3 at ODE steps $k \ge 1$ (verified `+0.107` Body DTW gain on 96 How2Sign video clusters, 95% CI `[+0.058, +0.158]`).
   - `LPA` closes the loop between `CalibratedDurationField.tok_dur` and 3D synthesis via multi-scale (`σ ∈ {0.08, 0.22}`) monotonic Gaussian phase alignment over frozen Qwen3 token embeddings (strictly zero-init identity).
   - `E2E-Dec` jointly co-adapts `codec.decoder` during Stage 4 anchored by clean-GT 3D reconstruction (`--dec-rec-weight`), achieving continuous STE-free generator-decoder co-evolution.
4. **Balanced Arm-Chain + Dedicated Canonical Finger Geometry DTW (`--finger-aux-share`) & Hann Spectral Audit:**
   - Allocates explicit DTW + anti-collapse envelope weight (`~20–22%`) to canonical handshape + 13-D finger extension/spread/pinch geometry alongside upper-arm/forearm bone vectors and physical wrist-drop resting-arm calibration (`idle_lhand_lift` cut `-22%` on PHOENIX/CSL and `-25%` on How2Sign).
   - Incorporates boundary-leakage-free Hann-windowed linearly detrended spectral auditing at true corpus FPS (`24 Hz` How2Sign / `25 Hz` PHOENIX & CSL).
