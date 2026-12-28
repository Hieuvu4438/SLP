---
status: exploring
created: 2026-12-28
---

# coupled_transport

Text → 3D SMPL-X sign motion, gloss-free, self-predicted length, trained per corpus from scratch (only frozen mBART features).

Addresses the exact bottlenecks diagnosed in `methods/decide_average_transport` (Tickets 1–4 + blind videos):
1. **Eliminates oracle GT-shape leakage in transport training (`gt_leak: false`)**: OOF transport pairs use the renderer's exact inference distribution instead of oracle GT handshapes, removing train–test mismatch and allowing **coupled 4-part cross-attending blind transport** across trunk+arms, left hand, right hand, and face with temporally smooth perturbations (`noise_smooth: 2.5`).
2. **Confidence-calibrated optimal-transport handshape decision (`gate: entropy`)**: Scales the OT frequency-balanced handshape blend by normalized posterior certainty `1 - H(p)/log K` (proven 4–6× accuracy separation on PHOENIX/CSL), preventing wrong hard snaps on ambiguous frames and noisy corpora (How2Sign) while preserving crisp lexical shapes where the renderer is sure.
3. **Articulator-factored 6D-rotation kinematic renderer (`repr: 6d`, `factored_head: true`)**: Predicts continuous 6D joint rotations (averaged across signers in 6D before SO(3) projection), conditions left/right hand heads on arm/wrist features, adds explicit global wrist/palm orientation loss and balanced hand joint supervision, and converges cleanly across all three corpora (`passes: 28`, tail-SWA `average: 0.25`).

Design, hypotheses, pre-registered criteria and log: [docs/01_thiet_ke.md](docs/01_thiet_ke.md), [docs/02_nhat_ky.md](docs/02_nhat_ky.md).
