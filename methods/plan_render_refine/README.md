---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-23
---

# plan_render_refine

## Hypothesis
Text-only generators (tokens, latents or flow) convey 13-33 % of the signs on PHOENIX and CSL-Daily, because one network
has to find out which sign comes when, and in whose posture, from a few thousand sentences. Splitting the problem should
raise the content without paying for it in DTW:

1. **plan** - which signs, in which order, how long;
2. **render** - a regression draws each sign on its own frames, with the signer as a separate variable;
3. **refine** - a flow carries the rendering to the distribution of real motion. It is told nothing about the sentence, so
   it can give back the movement that a regression averages away, but cannot exchange a sign. Only its fast part is used.

In short: *average what is slow (place and posture of an unknown signer), decide what is categorical (hand shape, rest,
hands that meet), transport what is fast.* Sampling with the same network and the same training pairs loses half of the signs.

No gloss is read by default. The names of the signs come from the sentences and the motion alone.

Evidence and design choices: `docs/slp_redesign/` (01 diagnosis, 02 literature, 03 pilots, 04 method, 05 plan).

## Method
| File | Content |
|---|---|
| `content.py` -> `slp.planning.words` | content words of a sentence (stop words from nltk, German and English stems, Chinese cut by jieba) |
| `sentence.py` | frozen mBART states: whole sentence, meaning of every planned sign; clip length by ridge regression |
| `names.py` -> `slp.planning.names` | the data write their own gloss: a CTC reader and a word-to-sign table teach each other |
| `signs.py` -> `slp.planning.reader` | the CTC reader (motion -> names) and forced alignment: frames of every sign in the TRAIN clips |
| `planner.py` -> `slp.planning.planner` | mBART with whole signs as output symbols; K-fold cross-fitting; joint beam search of the K models |
| `clips.py` | training clips on the GPU, time stretching, signers (from TRAIN annotations or clip names) |
| `renderer.py` | plan -> frames -> pose. Each arm has a signing pose, a rest pose and a probability of rest |
| `warping.py`, `losses.py` | losses along the optimal DTW path of the body and of each hand |
| `shapes.py` | code book of 64 real hand shapes per hand; the renderer gives their probabilities, decoding takes the likeliest |
| `transport.py` | the refiner: two flows that see nothing but their own state, one for trunk, arms and face, one for the fingers; learnt with two noise levels in one clip (`refiner.second`, from Self-Flow) |
| `refiner.py` | ablation: a flow that is told rendering, plan and sentence and samples a motion |
| `method.py` | training order and text-only decoding |

`plan` in `config.yaml` says what is rendered in order:

- `words`: the content words of the sentence.
- `self`: signs named by the data (`names.py`), written for a new sentence by the planner.
- `auto` (default): `self` if sentences were signed at least twice on average, so that one clip can confirm another
  (CSL-Daily: 2.8 clips per sentence), else `words` (PHOENIX, How2Sign: 1.0).
- `gloss`: annotated signs. Extra supervision; report it in a row of its own.
- `whole`: no plan, the renderer reads the sentence by cross-attention only (ablation).

Text-only decoding: every planned sign is taken as certain; the renderings of all training signers and of two renderers
(`renderer.nets`, other random starts) are averaged on one time line, the signers with weights share ** 0.5 (they are
aligned, so signs do not blur); the amplitude lost by this is restored; rest is decided frame by frame; the fingers move
70 % of the way to the likeliest real hand shape. `decode.signer=<name>` renders one known signer instead; report that as a
separate protocol.

Then the transport adds movement, and `decode.slow` says which part of it is used, in Hz for trunk + arms, fingers, face:

- `[1, 0, 0]` (default): movement of trunk and arms slower than 1 Hz stays as rendered. A second holds about two signs.
  What the sentence tells at this pace, the places of the signs, is drawn already; the rest is the posture of an unknown
  signer, and any guess at it is far from the reference. What is faster comes from the transport. The fingers are
  transported as a whole, for their shape is decided before; so is the face, for nothing is gained by holding it back (the
  distance does not see it, and jaw and expression would move a third less).
- `0`: only the mean posture of the clip stays. Movement as large and as fast as that of real signers, the same signs, at a
  larger distance to the reference, as for any motion that lively.

Hands that meet are an exception (`decode.meet`). Two hands that touch in different places never touch in the mean, so a
slow part that is averaged keeps them apart. Where the transported motion brings the wrists closer than 12 cm, the arms take
its slow part too; beyond 22 cm they do not; the change is smooth. This concerns one frame in twenty.

At both ends of a clip the motion returns to the rendering over `decode.fade` = 5 frames. The first and the last frame have
neighbours on one side only, so slow and fast cannot be told apart there, and an arm that is being lowered would fall.

Report both borders: a distance to the reference always prefers hands that move less, so one number alone says little.
Border and distances were chosen on the validation split of PHOENIX and are used on all corpora.

The sign reader only names and cuts training clips. It never scores, selects or steers an output.
The signer index of the training clips is used in training, never for a new text; `signer_labels=false` trains without it.

## How to run
```bash
pip install nltk jieba        # content words
python scripts/run.py --method plan_render_refine --data phoenix_smplx       --name prr_phoenix  --seeds 0,1,2
python scripts/run.py --method plan_render_refine --data csl_smplx           --name prr_csl      --seeds 0 method.save_planner=true
python scripts/run.py --method plan_render_refine --data how2sign_smplx_soke --name prr_how2sign --seeds 0 method.renderer.steps=7000 method.refiner.steps=6000
python scripts/run.py ... method.trained=<run folder> method.decode.slow=0       # everything transported, same networks
python scripts/run.py ... method.trained=<run folder> method.again=renderer      # signs and plans kept, renderers and flow trained again
python scripts/run.py ... method.plan=gloss                                       # side row with annotated signs
python scripts/run.py ... method.refiner.kind=sample method.refiner.start=1 method.refiner.layers=8   # ablation: sampling
python -m pytest -q tests/plan_render_refine
```
`method.debug_limit=40` gives a smoke run. A run stores `plans.json`, `predictions.npz` and the renderer and refiner;
`method.trained=<run folder>` takes the networks of a finished run instead of training, for another `decode` or another
split. With `plan: self` or `gloss`, new sentences need the planners: train with `method.save_planner=true` (0.7 GB each).
`docs/slp_redesign/audit/redecode.py` tries many decodings of one run.

## Results
Pilots and official runs (validation) are in `docs/slp_redesign/03_thi_nghiem.md`.

| Experiment | Data | Seeds | Metric (mean ± std) | Run dir / notes |
|---|---|---|---|---|

## Notes / log
- 2026-12-23: created. The renderer, its losses and the decoding give the same numbers as the pilot scripts for the same
  weights (largest difference 0).
- 2026-12-24: gloss-free by default (`plan: auto`), stored runs can be loaded again. Hand shapes are decided. The refiner
  transports instead of sampling (`transport.py`); the renderer keeps its learning rate and averages the weights of the
  second half of its steps.
- 2026-12-24, later: two noise levels in one clip when the flow learns, only the fast part of the transport is used, the
  mean of two renderers is shown, hands that meet take the slow part too, both ends of a clip return to the rendering.
