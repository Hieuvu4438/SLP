# crowd_path_flow · the path of sentences that nobody has signed

**Status (30/12/2026): closed as a method after one pilot.** PHOENIX validation, seed 0, own length, against the reported method: Body −0.049, Hands −0.009 (+0.036 at equal amplitude), SiCLIP +0.8 points; no threshold fixed beforehand was met and the gain is smaller than the spread between seeds. Decision: `docs/slp_research/lab/crowd/claude/decision.md`. Design and prior work: `docs/slp_research/lab/crowd/claude/design.md`.

A recording is one signer's answer to one sentence, and a network knows the recordings by heart after about four passes. Sentences are free. Here two teachers share the work:

| Teacher | Sentences | What it teaches |
|---|---|---|
| people | those of the training split | the whole motion, clip length, borders of the signs, amplitude |
| a crowd of five networks | 16,000 new ones, written by a small language model that has read the training captions | only the path, i.e. what changes slower than 1 Hz |

Why the split: two people who sign the same sentence agree on the slow part (60-67 % of the variance on CSL-Daily) and hardly on the fast part (below 11 % above about 1.5 Hz). The network, losses and schedule are those of `sign_residual_flow`; both sides of the crowd's losses go through the low-pass of `path.py`. At prediction there is one network and no crowd: sentence in, motion out, the length told by the network.

## Files

- `sentences.py` writes the sentences. It reads training captions only; validation sentences are given only to be left out.
- `docs/slp_research/audit29/crowd_label.py` lets the crowd sign them (needs the trained networks of `outputs/caf_improve/ckpt/`).
- `path.py` low-pass; `train.py` two teachers; `model.py`, `infer.py` the network. The other files are copies from `sign_residual_flow`'s line of work, unchanged.

## Run

```
python -m methods.crowd_path_flow.sentences phoenix outputs/slp_research/crowd/new_phoenix.json --number 16000 --apart outputs/slp_research/crowd/apart_phoenix.json
outputs/slp_research/crowd/label.sh label_phx phoenix outputs/slp_research/crowd/new_phoenix.json outputs/slp_research/crowd/phoenix_new.pt residual residual_s1,v23,plain,anchor memory=20
python -B outputs/residual/runner.py pilot docs/slp_research/lab/crowd/claude/crowd_phx_s0.yaml
```

## Controls

`train.crowd=null` is the reported method. `train.all_of_it=true` lets the crowd teach the whole motion. The deciding one gives `train.crowd` a file with the crowd's answers to the *training* sentences. Cost: twice the training of the reported method, plus the five networks of the crowd; the same at prediction.

## Known limits

Averaging makes motion smaller and slower, so amplitude and speed are reported next to the scores. All five networks start from V23 and share its errors. On How2Sign the crowd itself does not improve the hands.
