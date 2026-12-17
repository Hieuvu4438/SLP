# `core/` — Shared Foundation

Reusable infrastructure shared by all methods under `methods/motion_alignment/`:
- `data/`: SOKE 133-D pose split/join & deltas (`pose.py`), union bucketed dataset (`datasets.py`), exact SentencePiece → full mBART-large-cc25 text encoder (`text.py`).
- `geometry/`: Differentiable FP32 SMPL-X FK with exact sparse-vertex LBS `< 1e-6 m` (`fk.py`), full geometric reconstruction loss $L_{rec}$ (`losses.py`).
- `teachers/`: Frozen MaDiS (`s2`/`s4`), Uni-Sign Stage-1 ST-GCN (`stgcn.py`), MotionBERT, HandMDM THMR (`thmr.py`), sharded FP16 cache + FP64 stats (`adapters.py`), part guidance $A_p/G_p/V_c$ & SIGNTOK text alignment (`guidance.py`).
- `codec/`: Mask-aware RoPE/ResBlock/Transformer/adaLN-Zero layers (`layers.py`), `PartedMotionCodec` / `FlatMotionCodec` / `DirectIdentityCodec` (`codec.py`), `DurationPredictor` (`duration.py`).
- `optim.py`: AdamW parameter grouping, cosine warmup, dynamic `ModelEMA`, atomic checkpoint saving.
- `probes.py`: Latent spectrum, decoder noise sensitivity, text-shuffle $Q_p(t)$, PC-band substitution, part leakage, retrieval, paired cluster bootstrap.
