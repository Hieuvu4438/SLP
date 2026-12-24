"""Train-only donor counts before quality filtering."""

from collections import defaultdict
import json
from generate_val import DATA, split, Path
from configs.experiments.morae_slp.probe_how2sign_clock import metadata, group_key

out = {}
for ds in DATA:
    groups = defaultdict(list)
    if ds == "how2sign":
        meta = metadata(Path("data/processed/madis/How2Sign"), "train")
    for row in split(ds, "train").inputs:
        if ds == "how2sign":
            rec = meta[row["name"]]
            key = group_key(rec)
            if (
                len(key[1].split()) < 5
                or not 0 < float(rec["END_REALIGNED"]) - float(rec["START_REALIGNED"]) < 30
            ):
                continue
            sid = rec["VIDEO_NAME"]
        else:
            key = " ".join(row["text"].casefold().split())
            sid = row["name"].split("_")[1] if ds == "csl" else row["name"].rsplit("-", 1)[0]
        groups[key].append(sid)
    ok = [x for x in groups.values() if len(set(x)) >= 2]
    out[ds] = dict(groups=len(ok), clips=sum(map(len, ok)), largest=max(map(len, ok)))
Path(__file__).with_name("donors.json").write_text(json.dumps(out, indent=2))
