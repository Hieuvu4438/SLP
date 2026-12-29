# `SignGeoFit` — Physically-Grounded Holistic 3D Pseudo-GT, Anchored Metrics & SLP Research (`methods/pseudo_gt/`)

Clean modular workspace separating our 3D pseudo-GT pipeline (`SignGeoFit`), off-the-shelf backbone extractors, faithful reproductions of competing pseudo-GT papers, holistic SLP metrics, downstream SLP models, unified benchmarks, and 0.5× slow-motion qualitative renders.

## Directory Structure

```text
methods/pseudo_gt/
├── docs/                          # Literature review, diagnostic reports, journal & paper tables
├── output/                        # 0.5x slow-motion 3D SMPL-X qualitative comparison renders
└── src/
    ├── _paths.py                  # Shared path bootstrapper across all subpackages
    ├── common/                    # Dataset registry, SMPL-X kinematics, 2-cam alignment & sync utils
    ├── observers/                 # Frozen backbone extractors (RTMW, NLF-L, WiLoR, HaMeR, SMPLer-X, GVHMR, SMIRK, Pointmap)
    ├── pseudo_gt/                 # OUR 3D Pseudo-GT method (`SignGeoFit`: KinFuse-v2, R_ray, Swing-Twist, Mesh-SDF, Hybrid Face)
    │   └── legacy/                # Preserved v1/v2/v3/v4 versions for exact ablation reproducibility
    ├── baselines/                 # Faithful reproductions & loaders of competing pseudo-GT pipelines (SOKE, SignSparK, BLANC, M3T/LaCRoS, KEEPSIGN, DexAvatar, OSX, PIXIE, PyMAF-X, FrankMocap)
    ├── slp/                       # OUR downstream SLP method (`HAC-GeoFlow / HAC-Ambient`, `RelFlow`)
    ├── metrics/                   # OUR Holistic 16-control SLP Metrics Suite & SOKE/arXiv:2612.41070 metric audits
    └── benchmarks/                # Unified 4-tier pseudo-GT benchmarks, dataset diagnostics & qualitative renderers
        └── legacy_audits/         # Historical ticket 4–10 diagnostic scripts
```

## Quickstart Commands

```bash
# Run SignGeoFit pseudo-GT builder
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/pseudo_gt/signgeofit.py how2sign_pair val kinv2_no_phys_w signgeofit_v5 --hands hands1 --cpu

# Run faithful competing baseline reproductions
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/baselines/reproduce_baselines.py sgnify val keepsign_repro --hands hands3

# Run unified 4-tier benchmark & dataset diagnostics
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/benchmarks/audit_v7_dataset_signals.py
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/benchmarks/audit_v7_master_benchmark.py

# Run 0.5x slow-motion qualitative 3D mesh renders
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/benchmarks/render_qualitative_showcase.py --only all

# Run anchored holistic SLP metrics audit (arXiv:2612.41070 + 16 controls)
CUDA_VISIBLE_DEVICES="" python methods/pseudo_gt/src/metrics/audit_soke_metrics.py
```
