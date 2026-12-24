#!/bin/bash
set -euo pipefail
o=outputs/motion_alignment/bind
d=methods/motion_alignment/sign_binding
finish(){
 rc=$?
 echo "$rc" > "$o/replicate_exit"
 codex queue --thread "$CODEX_THREAD_ID" --resume --message "Job kiểm chứng proposal12 hai corpus còn lại kết thúc mã $rc. Kiểm tra outputs/motion_alignment/bind, tổng hợp cùng pilot CSL, cập nhật báo cáo sign_binding và báo người dùng. Không dùng test để tune."
}
trap finish EXIT
for ds in phoenix how2sign;do
 for arm in bind base;do
 echo "$ds $arm $(date -Is)" > "$o/replicate_current"
 bash "$d/run.sh" "$ds" "$arm" 600 0 > "$o/${ds}_$arm.log" 2>&1
 done
done
