#!/bin/bash
# usage: chain.sh <file>; runs the lines "gpu|cpu script log args" one after another; lines may be appended while it runs
cd /home/haipd/SLP; f=$1; n=${2:-1}
while true; do
  l=$(sed -n "${n}p" "$f"); [ -z "$l" ] && { [ -f "$f.stop" ] && exit 0; sleep 10; continue; }
  echo "$(date '+%d %H:%M:%S') start $l" >> "$f.log"; docs/caf_sign_improve/audit/run.sh $l; echo "$(date '+%d %H:%M:%S') end $l" >> "$f.log"; n=$((n+1))
done
