# CLAUDE.md

Research codebase. Read `README.md`, `methods/README.md` and
`docs/experiment_protocol.md` first.

- New method/idea -> `python scripts/new_method.py <name>`, code only inside
  `methods/<name>/`. Never import from another method; shared code goes into
  `src/slp/` with a test.
- Methods implement `fit(train, val)` / `predict(inputs)` only. Never compute
  reported metrics inside a method; never touch the test split in a method.
- Metrics live only in `src/slp/evaluation/metrics.py`, each with a unit test.
- Datasets: loader in `src/slp/data/`, register in `DATASETS`, add
  `configs/data/<name>.yaml`, document in `data/README.md`.
- Run everything through `scripts/run.py`; default split is `val`. Do not run
  `--split test` unless the user asks.
- Run `python -m pytest -q` after changes to `src/slp/` or any method.
- Do not hand-edit files in `results/` or `results/test_access_log.jsonl`.

## SLP research

When working on SLP proposals, method design, research experiments or paper
comparisons, use the project skill `/slp-research`. If it is unavailable in
the current session, read `.claude/skills/slp-research/SKILL.md` directly.
Resume from `docs/slp_research/STATE.md` after compaction. Preserve the
reported `methods/sign_residual_flow/` baseline. Keep new architectures in
new method folders. A status question alone does not authorize new runs.

For the `sign_residual_flow` session only (SLP tab 0, directive 2026-12-29),
read `docs/slp_research/STATE.md` and `docs/slp_research/RESIDUAL.md` on
resume, after compaction and before a new training decision. Prioritize
own-length DTW-JPE Body ↓, Hands ↓ and released SiCLIP R@1 ↑, plus natural
motion on blinded renders. Track DTW-PA-JPE separately. BLEU cannot offset
regression. Residual is the frozen control. A new mechanism is welcome.
Read `docs/slp_research/DESIGN.md` before proposing or selecting a method.
Require both a defensible scientific contribution and strong verified results.
A tuning-only win is a baseline. An unvalidated idea is a hypothesis.
Ticket 7 expansion and DAT/CT are parked. Never resume from archived plans.
One falsifiable question per decision, one reviewed run at a time. Record
the result before expanding. Other projects and pseudo_gt keep their scope.

SLP tab 0 and AGY tab 2 are paired across research rounds until a strong,
original method has been verified. Read `docs/slp_research/lab/WORKFLOW.md`
and `docs/slp_research/lab/ACTIVE` for the current brief. A failed idea,
one pilot, an unanswered handoff or an overnight checkpoint does not end
this assignment. After a decision Claude opens the next brief and updates
ACTIVE so AGY can follow. Keep one reviewed GPU job at a time for tab 0.
Claude owns the main method and queue. AGY tab 2 pursues a parallel
research track and may run one additional GPU process when memory allows.
See docs/slp_research/lab/INDEPENDENT.md. Check for their findings
before a pilot and before promotion. Record disagreements and the deciding
evidence. Do not launch another agent or send keystrokes between sessions.
