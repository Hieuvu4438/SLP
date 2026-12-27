#!/bin/bash
# Everything a rule asks of new runs, against a reference: paired scores, amplitude, reach of the fingers, error part by part,
# nearness to the own sentence. CPU only, one after another.
# usage: judge.sh <corpus> <reference> <output> ...   (names as in outputs/caf_improve/pred, e.g. anchor_residual anchor_chain)
cd /home/haipd/SLP; c=$1; shift; A=docs/caf_sign_improve/audit; L=outputs/caf_improve/logs; n=(); for x in "$@"; do n+=("caf:$x"); done; t=${c}_${*: -1}
python $A/paired.py $c "$@"
python - $c "$@" <<'E2'
import json
import sys
c, *names = sys.argv[1:]
last = {(r["corpus"], r["name"]): r for r in map(json.loads, open("outputs/slp_redesign/scores.jsonl"))}
for n in names:
    r = last[c, n]
    print(f"{n:32s}" + "  ".join(f"{k} {r[k]:.3f}" for k in ("amp_l", "amp_r", "spd_r", "length")))
E2
export T=1
many=400; [ $c = phoenix ] && many=0
$A/run.sh cpu curl judge_curl_$t $c $many "${n[@]}";               /usr/bin/grep "^$c .* right" $L/judge_curl_$t.log
$A/run.sh cpu chain_error judge_chain_$t $c 500 "${n[@]}";         /usr/bin/grep "^$c caf" $L/judge_chain_$t.log
many=0; [ $c = how2sign ] && many=600
$A/run.sh cpu alignability judge_align_$t $c $many "${n[@]}";      /usr/bin/grep "^$c\|minus" $L/judge_align_$t.log | sed 's/% of the distance to other sentences: //'
$A/run_prr.sh cpu lively judge_real_$t $c "${n[@]}"
python - $L/judge_real_$t.log <<'E2'
import ast
import re
import sys
for line in open(sys.argv[1]):
    m = re.match(r"(caf:.+?) (\{'n'.*)", line)
    if m:
        d = ast.literal_eval(m.group(2))
        print(f"{m.group(1):36s} Frechet distance to real motion {d['fgd_judge']:6.1f} (other reader {d['fgd_reader']:6.1f})")
E2
$A/run.sh cpu stitch judge_stitch_$t $c 200 "${n[@]}";            /usr/bin/grep "caf\|real" $L/judge_stitch_$t.log
