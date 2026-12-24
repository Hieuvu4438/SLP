import json
from pathlib import Path

for ds in ["csl", "phoenix", "how2sign"]:
    p = Path(__file__).with_name(ds + ".json")
    if not p.exists():
        continue
    x = json.loads(p.read_text())
    print(ds)
    for a in [
        "body left right body_step neck shoulders elbowL elbowR wristL wristR face gap_cm gap_p gap_g gap_low_p gap_low_g",
        *[
            " ".join(
                h + j
                for j in "step body_clock palm_deg palm_body_clock local_deg parent_deg fix_orientation fix_shape fix_parent fix_local tipshape w_amp_p w_amp_g c_amp_p c_amp_g w_speed_p w_speed_g c_speed_p c_speed_g low_p low_g high_p high_g nose_p nose_g bias_x bias_y bias_z".split()
            )
            for h in "LR"
        ],
    ]:
        print(" ".join(f"{k}={x[k][0]:.2f}" for k in a.split()))
    for k, v in x["by_length"].items():
        print(
            k,
            *[round(v[z], 2) for z in ["count", "n", "pred", "mae", "body_step", "Lstep", "Rstep"]],
        )
