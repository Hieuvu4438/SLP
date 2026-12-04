# Articulator Spectral Flow

status: exploring

Text-only conditional flow matching over SOKE-133 motion. Articulator tokens share a clock, exchange context across temporal grids, and attend to language at both scales. The network generates in Euclidean rotation-column coordinates. The SOKE rig decodes the endpoint as rotations.

See [architecture research](DESIGN.md) for module rationale, prior work, benchmark targets and evaluation protocol. The standard runner handles official dev and test evaluation.

    python scripts/run.py --method articulator_spectral_flow --data phoenix_smplx --name asf_phoenix --seeds 0

Use method.model.mode=flat or method.model.mode=parts for capacity controls. Set method.flow.detail_weight=0 for an architecture-only comparison across all three modes. How2Sign benchmark runs use how2sign_smplx_soke.

The implementation uses the shared mBART weights and neutral SMPL-X files under third_party/SOKE/deps. It needs no new pretrained weights. The text bytes backend is for local smoke checks.

[Pilot results and current benchmark status](RESULTS.md) include velocity and an independent back-translation check. The experiment module runs the controls on official dev:

    python -m configs.experiments.articulator_spectral_flow.screen --modes flat parts temporal spectral

Use method.optimization.multilingual=true to draw training and validation motion from all three corpora under the respective SOKE protocols. Prediction still uses only the target corpus inputs. Model checkpoints can be loaded for prediction on another corpus with the corresponding data config. For interrupted training resume, set method.optimization.resume_from to the source checkpoints directory and specify the desired total epochs. The runner stores best model.pt, last training.pt and a SOKE-compatible predictions.npz.

Evaluate a saved checkpoint without training with the checkpoint runner. It reads the saved configuration and refuses test evaluation on a dirty worktree.

    python -m configs.experiments.articulator_spectral_flow.evaluate_checkpoint <run>/checkpoints --split val

Compare predictions by clip ID on the full official dev split with paired SOKE scores, the two body PA conventions, path-normalized errors and hand motion dynamics. Use the MaDiS virtualenv for the optional mBART back-translator.

    PYTHONPATH=src third_party/MaDiS/.venv/bin/python -m configs.experiments.articulator_spectral_flow.compare_dev \
      --data phoenix_smplx --backtranslator outputs/bt/phoenix_mbart/best.pt \
      --out outputs/articulator_spectral_flow/phoenix_full_dev.json \
      parts=<parts-run>/predictions.npz spectral=<spectral-run>/predictions.npz temporal=<temporal-run>/predictions.npz

The caption probe keeps the primary caption's predicted frame count and initial noise fixed, then generates a reciprocal caption swap. It also measures the effect of resampling noise under the original caption.

    python -m configs.experiments.articulator_spectral_flow.probe_caption <run>/checkpoints --out <probe-dir>
    PYTHONPATH=src third_party/MaDiS/.venv/bin/python -m configs.experiments.articulator_spectral_flow.compare_dev \
      --allow-subset --fast --intervention <probe-dir>/intervention.json \
      --backtranslator outputs/bt/phoenix_mbart/best.pt --out <probe-dir>/score.json \
      true=<probe-dir>/true.npz swap=<probe-dir>/swapped.npz

Optional length bucketing groups nearby durations within shuffled windows of batches. Set method.optimization.bucket_window_batches=8 for a candidate run and use the same setting for its controls. Grouping changes the training order and, for minibatch OT, the matching candidates.

For a matched continuation from a completed PHOENIX checkpoint, train both control and semantic variants sequentially. Use the independently trained Qwen back-translator as the main semantic readout by passing --bt-architecture qwen and outputs/bt/phoenix_qwen/best.pt to compare_dev.

    python -m configs.experiments.articulator_spectral_flow.finetune_semantics <run>/checkpoints \
      --teacher outputs/bt/phoenix_mbart/best.pt

The optional method.optimization.text_cache_mib setting bounds the tensor storage of frozen text features in CPU memory during training and validation. Rows are keyed by caption, language and autocast precision. The same trainable projection remains downstream. The cache is cleared before sampling. Both arms of the supplied warm fine-tune use the same cache setting.

Use compare_phase on complete dev archives to distinguish absolute motion amplitude, centered trajectory shape, and timing of the velocity envelope. The reported best global shift uses the reference and is a diagnostic. The normalized-progress results do not replace fps-based RMS or SOKE DTW.

    python -m configs.experiments.articulator_spectral_flow.compare_phase \
      --out outputs/articulator_spectral_flow/phoenix_phase.json \
      parts=<parts-run>/predictions.npz spectral=<spectral-run>/predictions.npz

Band-selective CFG is optional and requires a checkpoint trained with nonzero text dropout. Use --guidance 2 --detail-guidance 1 with evaluate_checkpoint or probe_caption. Five Euler steps then use ten denoiser evaluations. Setting both gains to 1 keeps the five-evaluation baseline.

To isolate text encoder tuning from pose teacher supervision, run the same warm-start comparison with a trainable mBART suffix:

    python -m configs.experiments.articulator_spectral_flow.finetune_semantics <parts-run>/checkpoints \
      --name asf_phoenix_text_tail --text-last-layers 2 --text-lr 2e-5 --epochs 3

A handshape continuation keeps the source checkpoint's semantic teacher in both arms and adds a similarity-invariant loss on 21-joint hand shapes to the candidate:

    python -m configs.experiments.articulator_spectral_flow.finetune_semantics <semantic-run>/checkpoints \
      --name asf_phoenix_handshape --handshape-weight 2 --epochs 3

To compare ambient linear, projected-chord and SO(3) geodesic transport from the same endpoint-predicting checkpoint, use the matched warm-start runner:

    python -m configs.experiments.articulator_spectral_flow.finetune_semantics <semantic-run>/checkpoints \
      --name asf_phoenix_rotpath --rotation-paths --epochs 3
