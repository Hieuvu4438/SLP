# SignRAE

The executable path used for the three **SignRAE (Ours)** test rows. The original
run configurations and `metrics.json` match the table below. The runs use seed 0.
Their Git revisions differ only in `results/test_access_log.jsonl`.

| Test set | Original commit | Body JPE | Hand JPE | Body PA-JPE | Hand PA-JPE |
| --- | --- | ---: | ---: | ---: | ---: |
| PHOENIX-2014T, 642 clips | `1b84c9b` | 4.88 | 6.44 | 4.31 | 1.28 |
| CSL-Daily, 1,176 clips | `3db1a98` | 6.08 | 8.07 | 5.43 | 1.46 |
| How2Sign, 2,316 clips | `4b58767` | 6.99 | 10.03 | 6.22 | 2.33 |

Body PA-JPE is `soke_dtw_pa_jpe_body_ua`. Procrustes alignment is fit on the 12
upper-body points themselves. Hand scores average the two independently aligned
hands. The original experiment names are `morae_v2ctrl_phoenix_only_test`,
`morae_v2ctrl_csl_60k_cont_test`, and `morae_v2ctrl_how2sign_only_test`.
See the [test log](../../results/test_access_log.jsonl) and
[method description](../morae_slp/docs/METHOD_V3.md).

## Code path

| Stage | Functions and classes |
| --- | --- |
| Masked motion pretraining | [`sample_group_mask`](src/signrae/data.py), [`SignJEPA.loss`, `update_teacher`](src/signrae/jepa.py), [`train_jepa`](src/signrae/stages.py) |
| 64-D framewise latent | [`LatentSpace`, `autoencoder_losses`](src/signrae/autoencoder.py), [`train_autoencoder`, `calibrate`](src/signrae/stages.py), [`Method._cache_latents`](src/signrae/method.py) |
| Dataset-specific velocity CFM | [`Method.fit`, `_flow_losses`, `training_pair`](src/signrae/method.py), [`TextEncoder`](src/signrae/text.py), [`LatentDiT`, `DurationHead`](src/signrae/dit.py) |
| One sample per sentence | [`Method._sample`, `_noise`, `euler`](src/signrae/method.py) and [`LatentSpace.decode_flow`](src/signrae/autoencoder.py) |
| Four table metrics | [`SMPLXJoints`, `pairwise_part_cost`, `dtw_cost`, `evaluate`](src/signrae/evaluate.py) |

The motion stages use the union of the three training splits. The generators
fine-tune SOKE mBART with token dropout, fit normalized latent velocities and
select EMA weights by dev flow loss. Inference uses the predicted duration and
five Euler steps at CFG 1. Temperature is 1.0 for PHOENIX and How2Sign, 0.7 for
CSL. CSL continues its 60k-update run for 40k more updates with the same latent
statistics. The intermediate CSL run supplies the checkpoint for continuation.

## Run

Install with `python -m pip install ./methods/signrae` from the SLP root. The
package can also be installed directly from this directory. Run the commands
from the workspace containing these data and asset paths. Full training uses
CUDA with bfloat16 support.

| Input | Default path |
| --- | --- |
| Packed PHOENIX, CSL and How2Sign | `data/processed/madis/{Phoenix_2014T,CSL-Daily,How2Sign}` |
| SOKE normalization tensors | `third_party/SOKE/deps/stats/{mean.pt,std.pt}` |
| SOKE compact mBART and `map_ids.pkl` | `third_party/SOKE/deps/mbart-h2s-csl-phoenix/` |
| Neutral SMPL-X rig | `third_party/SOKE/deps/smpl_models/smplx/SMPLX_NEUTRAL.npz` |

The parent repo provides the three [data packers](../../scripts). Asset paths
can be set with `SLP_SOKE_STATS`, `SIGNRAE_MBART` and `SLP_SMPLX_DIR`. Use the
official fits and split files. The How2Sign loader follows the original
2,316-clip test protocol with SOKE frame subsampling and failed-fit exclusions.
[SOKE assets](https://github.com/2000ZRL/SOKE/tree/5cbc55d84b5a7cbf05a9cf020c468052e8d94d00)

```bash
signrae pretrain jepa --out outputs/signrae/jepa
signrae pretrain ae --jepa outputs/signrae/jepa/jepa.pt --out outputs/signrae/ae

signrae train phoenix --ae outputs/signrae/ae/ae.pt --out outputs/signrae/phoenix
signrae train how2sign --ae outputs/signrae/ae/ae.pt --out outputs/signrae/how2sign
signrae train csl_stage1 --ae outputs/signrae/ae/ae.pt --out outputs/signrae/csl_stage1
signrae train csl_stage2 --ae outputs/signrae/csl_stage1/checkpoints/ae.pt \
  --flow outputs/signrae/csl_stage1/checkpoints/model.pt --out outputs/signrae/csl

signrae predict --run outputs/signrae/phoenix --split test \
  --out outputs/signrae/phoenix/predictions.npz
signrae evaluate phoenix_smplx --predictions outputs/signrae/phoenix/predictions.npz
```

For CSL or How2Sign, use the corresponding run directory and pass `csl_smplx`
or `how2sign_smplx_soke` to `evaluate`. To reuse an original checkpoint, point
`--run` at its directory with `config.yaml` and `checkpoints/model.pt`.
For individual sentences, use `predict --input` with JSONL rows containing
`name`, `text`, and `lang` (`de_DGS`, `zh_CSL`, or `en_ASL`).

The extracted implementation produced element-for-element identical poses on
two inputs from each original checkpoint and identical scores on those six
archived predictions. A reduced real-data run from the installed package
completed every training stage, including the CSL-style continuation, and ran
prediction and evaluation. The table reports the original full-test logs.
