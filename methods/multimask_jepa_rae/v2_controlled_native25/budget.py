"""Training cap and lab-time projection; the profile can be replaced with measured v2 rates."""

DEFAULT = {
    "basis": "legacy seed17 elapsed intervals multiplied by a native25 allowance",
    "ssl_early_s": [1.15, 1.50],
    "ssl_late_s": [.72, 1.02],
    "codec_s": [.51, .85],
    "full_h_s": [.51, .96],
    "flow_s": [.19, .28],
    "length_s": [.03, .07],
    "audit_hours": [.15, .50],
    "A_aux_hours_per_arm": [.20, .65],
    "B_aux_hours_per_arm": [.35, .90],
    "C_aux_hours_per_arm": [.75, 1.60],
    "D_aux_hours_per_arm": [1.10, 2.30],
    "test_hours_per_arm": [.11, .40],
}


def estimate(cfg, profile=None):
    rate = DEFAULT | (profile or {})
    if any(len(pair) != 2 or not 0 <= pair[0] <= pair[1]
           for key, pair in rate.items() if key != "basis"):
        raise ValueError("Provide nonnegative [low, high] stage intervals")
    a, b, c, d = [cfg["rungs"][r] for r in "ABCD"]
    candidates = len(cfg["candidates"])
    n_b = min(a["keep"], candidates)
    n_c = min(b["keep"], n_b)
    n_d = min(c["keep"], n_c)
    repeats = len(cfg["confirm_seeds"])
    n_seed = 1 + repeats
    def total(steps, rates, extra):
        return [round(sum(n * rate[k][i] / 3600 for n, k in zip(steps, rates, strict=True))
                      + sum(n * rate[k][i] for n, k in extra), 2) for i in range(2)]
    rows = {
        "audit": total((), (), [(1, "audit_hours")]),
        "A": total([candidates * a["ssl"], candidates * a["full"]], ["ssl_early_s", "full_h_s"],
                   [(candidates, "A_aux_hours_per_arm")]),
        "B": total([n_b * (b["ssl"] - a["ssl"]), n_b * b["codec"], n_b * b["flow"],
                    cfg["length_updates"]], ["ssl_early_s", "codec_s", "flow_s", "length_s"],
                   [(n_b, "B_aux_hours_per_arm")]),
        "C": total([n_c * (c["ssl"] - b["ssl"]), n_c * c["codec"], n_c * c["flow"]],
                   ["ssl_late_s", "codec_s", "flow_s"], [(n_c, "C_aux_hours_per_arm")]),
        "D": total([n_d * (d["ssl"] - c["ssl"]), n_d * d["codec"], n_d * d["flow"],
                    n_d * cfg["refine_updates"]],
                   ["ssl_late_s", "codec_s", "flow_s", "codec_s"], [(n_d, "D_aux_hours_per_arm")]),
        "D_confirm_seeds": total([n_d * repeats * b["ssl"],
                                 n_d * repeats * (d["ssl"] - b["ssl"]),
                                 n_d * repeats * d["codec"], n_d * repeats * d["flow"],
                                 repeats * cfg["length_updates"], n_d * repeats * cfg["refine_updates"]],
                                ["ssl_early_s", "ssl_late_s", "codec_s", "flow_s", "length_s",
                                 "codec_s"], [(n_d * repeats, "D_aux_hours_per_arm")]),
        "locked_test": total((), (), [(n_seed * min(2, n_d), "test_hours_per_arm")]),
    }
    return {"basis": rate["basis"], "active_arms": [candidates, n_b, n_c, n_d],
            "gpu_hours_one_process": rows,
            "first_seed_screen_hours": [round(sum(rows[r][i] for r in ("audit", "A", "B", "C")), 2)
                                        for i in range(2)],
            "full_hours": [round(sum(r[i] for r in rows.values()), 2) for i in range(2)],
            "notes": ["Fresh downstream training budgeted each rung even if teacher is reused",
                      "Rescue arms, optional controls and union experiments are additional",
                      "Early stopping can reduce wall time; queue time is excluded",
                      "Locked test budget applies only after a finalist is selected"]}
