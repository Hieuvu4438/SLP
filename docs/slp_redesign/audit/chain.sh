#!/bin/bash
# usage: chain.sh <file>; runs "gpu|cpu script log args" lines one after another, new lines may be appended while it runs
cd /home/haipd/SLP; f=$1; n=1
while true; do
  l=$(sed -n "${n}p" "$f"); [ -z "$l" ] && { [ -f "$f.stop" ] && exit 0; sleep 10; continue; }
  echo "$(date +%H:%M:%S) start $l" >> "$f.log"; docs/slp_redesign/audit/run.sh $l; echo "$(date +%H:%M:%S) end $l" >> "$f.log"; n=$((n+1))
done
