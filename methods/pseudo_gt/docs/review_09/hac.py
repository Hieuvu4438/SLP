"""Re-score 21 archived SLP runs. Keep Ambient and Rel-CFG in different summaries."""

import audit_setup  # noqa: F401
import hac_relflow as hac

available = sorted(p.parent.name for p in hac.HAC_OUT.glob("*/val_preds.npz"))
assert len(available) == 21, available
for ambient in (True, False):
    run_names = [name for name in available if name.startswith("v3_hac_full_") != ambient]
    print("Runs", run_names)
    hac.eval_runs(run_names)
