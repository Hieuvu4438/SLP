# Sign binding pilot

[Proposal 12 · Báo cáo và thực nghiệm](proposal12_sign_binding/README.md)
From SLP root, run bash methods/motion_alignment/sign_binding/run.sh csl bind 600 0.
Each run continues a frozen-source BiDiFlow S2 checkpoint with the codec frozen. The trainer adapts configs/experiments/motion_alignment/bidiflow_study.py. The last checkpoint is evaluated with predicted duration, four steps, CFG 1. Intermediate validation on 48 items uses reference durations and is diagnostic only.
Arms are base (continued S2), bind (different recording), shift (different recording with finger features shifted 16 of 48 bins), self (same recording, confined to eligible pairs).
Weights and metrics live in outputs/motion_alignment/bind/<dataset>/<arm>_<steps>_<seed>. Use a fresh output root if repeating an existing experiment. Cached observations require the same codec and dataset revision.
The auxiliary update uses the gradient of the mean primary cost multiplied by the draw count. This recovers each example's gradient because the primary loss is separable before reduction. Repulsion, duration, envelope and latent terms are kept outside this projection. Orthogonality holds at the finger output only.
The CSL pilot uses the final checkpoint, not a best-of-test selection. The study's historical SiCLIP score has known mask limitations described in methods/motion_alignment/sign_binding/proposal12_sign_binding. Inspect pilot_binding.json and full geometry before any scaling decision.

[Validation results](RESULTS.md) · [Metrics](validation.json)

[Proposal 13 · Chẩn đoán trên 3.318 clip và phương pháp mới](../bimanual_transport/proposal13/README.md) · [36 video so sánh GT](../../../outputs/motion_alignment/bind/audit13/gallery/index.html)
