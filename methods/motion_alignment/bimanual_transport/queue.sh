#!/bin/bash
set -euo pipefail
o=outputs/motion_alignment/bimanual
d=methods/motion_alignment/bimanual_transport
mkdir -p "$o"
finish(){
 rc=$?
 echo "$rc" >"$o/exit_code"
 codex queue --thread "$CODEX_THREAD_ID" --resume --message "Proposal13 How2Sign pilot dừng mã $rc. Kiểm tra outputs/motion_alignment/bimanual và tiếp tục goal theo gates. Không dùng test để tune."
}
trap finish EXIT
for arm in role base noenv norep neither;do
 dir=$o/how2sign_${arm}_600_0
 if [[ -s "$dir/metrics.json" ]];then continue;fi
 echo "$(date -Is) $arm" >"$o/current"
 bash "$d/run.sh" how2sign "$arm" >"$o/$arm.log" 2>&1
done
