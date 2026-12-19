---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-20
---

# CAF-Sign: Chereme-Anchored Co-Evolving Flow LLM (`chereme_anchor_flow`)

Standalone, gloss-free, retrieval-free 3D Sign Language Production method targeting state-of-the-art performance surpassing **SEEL** (`arXiv:2611.33588`) across **PHOENIX-2014T**, **CSL-Daily**, and **How2Sign** while simultaneously resolving regression-to-mean, wrist-orientation collapse, simultaneous chereme unbinding, phantom idle-hand lift, and duration bias.

## Research Documentation

- [01 · Empirical Problem Taxonomy & Diagnostic Audit](docs/01_problem_diagnosis_and_audit.md)
- [02 · Literature Synthesis & 3-Round Adversarial Peer Review](docs/02_literature_and_critical_review.md)
- [03 · Full End-to-End Method Specification (CAF-Sign)](docs/03_method_proposal_caf_sign.md)
- `docs/04_experiments_ablations_and_sota_results.md` *(populated as gated experiments complete)*

## Package Structure (100% Standalone — Zero Cross-Method Imports)

- `geometry.py`: Smooth 6D-$SO(3)$ $\leftrightarrow$ axis-angle math, exact matrix-direct sparse SMPL-X FK (`< 1e-6 m` match to `slp.evaluation.smplx_fk.SMPLXJoints`), Stokoe chereme 3D descriptors (body landmarks, full $3\times 3$ $SO(3)$ palm frames, canonical handshapes, hold-nucleus salience, deterministic hand-activity / zero-dropout detection).
- `codec.py`: `KinemaCheremeCodec` — Stride-4, 4-stream chereme-factored (`128-D = [32 Body/Face, 32 Wrist SE(3)+Activity, 32 L-Hand, 32 R-Hand]`) continuous 6D-$SO(3)$ codec + `LatentStandardizer`.
- `flow_llm.py`: `CheremeAnchorFlowLLM` — Full 28-layer Bidirectional `Qwen3-0.6B` with **Soft-Re-Anchored Staggered Coarse-to-Fine Flow (6 ODE steps)**, Smooth-GP Prior, and **Calibrated Non-Regressive Lexical Duration Field**.
- `objectives.py`: **Continuous Anchor-GET (`CA-GET`)**, **Single-Path Chereme-Bound Soft-DTW Divergence** with Hold-Nucleus Salience & Full-$SO(3)$ Palm Orientation, **Full-Orientation Anti-Collapse Envelope & $M=2$ Energy-Score Repulsion**, and **Train-Only Fine-Grained Contrastive Semantic Reader** (zero SiCLIP leakage).
- `diagnostics.py`: 4-pillar audit suite (official SOKE metrics, path-normalized DTW, full-orientation realism & 5-defect physical audit, 4-chereme simultaneous same-frame binding coverage, wrist XYZ & palm orientation degrees).
- `train.py`: Sequential single-GPU 4-stage pipeline (`train-codec`, `cache-latents`, `train-stage2-multi`, `run-caget`, `train-reader`, `train-stage4`, `eval-val`).
- `eval_frozen.py`: Official locked single-pass `test` evaluator with 10,000-sample paired cluster bootstrap CIs and `results/test_access_log.jsonl` provenance logging.
- `method.py` & `config.yaml`: Full `BaseMethod` conformance (`fit`/`predict`) verified by `pytest tests/test_methods.py`.
