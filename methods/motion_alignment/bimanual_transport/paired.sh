#!/bin/bash
set -euo pipefail
o=outputs/motion_alignment/bimanual
d=methods/motion_alignment/bimanual_transport
while [[ ! -s $o/exit_code ]]; do sleep 30; done
[[ $(cat $o/exit_code) == 0 ]]
for ds in csl phoenix; do
 for arm in pair base role; do
  echo "$(date -Is) $ds $arm" >"$o/current_pair"
  bash "$d/run.sh" "$ds" "$arm" >"$o/${ds}_$arm.log" 2>&1
 done
done
echo 0 >"$o/pair_exit"
