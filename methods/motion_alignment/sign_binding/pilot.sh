#!/bin/bash
set -euo pipefail
o=outputs/motion_alignment/bind
d=methods/motion_alignment/sign_binding
finish(){
 rc=$?
 echo "$rc" > "$o/exit_code"
 codex queue --thread "$CODEX_THREAD_ID" --resume --message "Job pilot proposal12 CSL đã dừng với mã $rc. Kiểm tra outputs/motion_alignment/bind, xử lý lỗi nếu có, báo cáo kết quả val và tiếp tục goal sign_binding theo gates. Không chạy test từ cây dirty."
}
trap finish EXIT
for arm in bind base shift self; do
 echo "$arm $(date -Is)" > "$o/current"
 bash "$d/run.sh" csl "$arm" 600 0 > "$o/$arm.log" 2>&1
done
