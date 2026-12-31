---
status: abandoned   # exploring | promising | final | abandoned
created: 2026-12-29
---

# sign_neighbour_flow

Never trained. There is no result.

## Question
Would the generator generalise better if every motion token saw only its own sign and the neighbouring ones instead of the whole sentence?

## Why it was dropped
It was refuted before training (`docs/slp_research/lab/nf29/claude/decision.md`, `docs/slp_research/REVIEW_29.md`): at least 95 % of the error is already there on
the sentences the network has learnt from, so there is next to nothing to win by better generalisation through less context.

## Known faults of the code
- The network is local within a single call only. The order of the steps (`token_scale_ids`), the 3D feedback through the codec and the six steps of the flow all
  carry information further.
- In phase 2 (`train.py`, around line 221) clips with `mine=False` have no sign borders, so they become one window as long as the clip. That is slow and not local.

## Notes / log
- 2026-12-29: created, never run.
