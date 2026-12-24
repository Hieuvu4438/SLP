"""Print lively.py logs as one table. usage: show_lively.py <log name> [...]"""

import ast
import re
import sys

for name in sys.argv[1:]:
    for line in open(f"outputs/slp_redesign/logs/{name}.log"):
        m = re.match(r"(.+?) (\{'n'.*)", line)
        if m:
            d = ast.literal_eval(m.group(2))
            print(f"{m.group(1):30s} FGD {d['fgd_judge']:6.1f} {d['fgd_reader']:6.1f} spread {d['spread_judge']:.2f} amp {d['amp_raw'][0]:.2f} {d['amp_raw'][1]:.2f} low speed {d['speed_low'][0]:.2f} {d['speed_low'][1]:.2f} raw speed {d['speed_raw'][0]:.2f} {d['speed_raw'][1]:.2f}")
