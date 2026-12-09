# ssl_slp: pinned SSL_SLP (SignRAE) frame model

Source: `methods/multimask_signrae` at commit `d153337038576a818b9fb8acd1ef91d7bb80c55d` (committed state only;
uncommitted work in that folder was not copied). The `test_affinity_v3_ssl.py` provenance test
re-checks these hashes against `git show` when that commit is available.

| file | source sha256 | copy |
| --- | --- | --- |
| layers.py | `4b9650db70ce539aef2909cb46ae2ca2a31ce9d94200bb4a86a266a60cb4a3d9` | verbatim |
| jepa.py | `8dac5d2656bb2e371bc74e72fb4e66b45c3d68ac8223350543c53421264f2f29` | verbatim |
| autoencoder.py | `98b2f3f201b34c1eb6edec4998fac8b6885a7ce4ce8532c0229d4f6f54bcd785` | edited |
| dit.py | `056d05c6d24c970578aff26f7d595e91723887fbcb22db60aa062265464543cb` | verbatim |
| text.py | `b7ab8eafc75333d569e0f1d5379dfcee20f4d602dff0d1d9839a65e59b612013` | verbatim |
| data.py | `54c6b8fe2e4a9d2788bddaf250f56a3370127b4c4b7e6f85865a7cd445b749b0` | verbatim |
| masking.py | `aa6882836ed2ffcb830ff340f6adb782a807c1585fe61e36b1e5b75d266a89d5` | verbatim |
| training.py | `c9de3a324af2ba5987b8ae64c5baad59ed56481e5df41b92235f1c72d7f301b9` | verbatim |
| stages.py | `8e332b48838f3d08e061ed83173c90f47ba1a0cc8250a086ff55776d63f88532` | edited |
| method.py | `d86271d804334313bd9c725deb0f794f1f29e885ee7e1ec00ff701185230cd6c` | verbatim |
| evaluate.py | `4ef71090f07946de08be7768918b28013d14b9a27cbdac749c582e4c3dcb7089` | verbatim |
| config.yaml | `d12252cd2196f32a3a3f771b558845958b79ae535bf2a9084855a248874945eb` | verbatim |

## Local edits (all marked with an `affinity_v3` comment)

1. `stages.build_mask_policy`: when `jepa.mask.affinity_weights` is set, R1 uses
   `affinity_v3.frame_policy.AffinityFramePolicy`. That is the core family sampler on the
   p = 1 frame grid. Frame encoder only.
2. `stages.space_spec` and `autoencoder.LatentSpace`: a third latent-space kind,
   `v2_teacher`, for R2. Its provider (`v2_teacher.py`, new) wraps the frozen core v2 EMA
   encoder and the unchanged `JointTimeAdapter`. `LatentSpace.load_teacher` refuses this kind:
   the core teacher loads strictly through `provider.load_v2_teacher`.

The `jepa` and `joint_time` behaviour of the source is unchanged. Unused imports
(ruff F401) are kept as in the source.
