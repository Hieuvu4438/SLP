#!/usr/bin/env bash
set -euo pipefail

SRC=/home/haipd/SLP/methods/pseudo_gt/src
OUT=/home/haipd/SLP/outputs/pseudo_gt
LOGS=$OUT/logs

echo "=== PRE-JOB GPU & DISK CHECK ==="
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
df -h /home/haipd/SLP
du -sh $OUT

echo "=== [1/5] EXTRACT WILOR HANDS1 (STEP=2) ON REMAINING CLIPS OF 450 HOW2SIGN TRAIN ==="
source /home/haipd/miniconda3/etc/profile.d/conda.sh && conda activate wilor
NAMES=$OUT/train_nlf_clips.txt python $SRC/observe_hands.py how2sign train 1 2 | tee $LOGS/hands_h2s_train450.log
conda deactivate

echo "=== [2/5] BUILD HOLISTIC OURS_V3 ON ALL 450 HOW2SIGN TRAIN CLIPS (CPU IS 3X FASTER FOR SMALL KINEMATICS) ==="
CUDA_VISIBLE_DEVICES="" NAMES=$OUT/train_nlf_clips.txt python $SRC/build_pseudo_gt_v3.py how2sign train kinv2_no_phys_w ours_v3 --hands hands1 --twist-gamma 0.70 --cpu | tee $LOGS/build_ours_v3_h2s_train450.log

echo "=== [3/5] CACHE TOKEN-LEVEL GOOGLE/MT5-BASE EMBEDDINGS (450 TRAIN + 123 VAL) ==="
ls $OUT/poses/ours_v3/how2sign/val/*.pkl | xargs -n1 basename | sed 's/\.pkl$//' | sort > $OUT/val_h2s_123.txt
python $SRC/hac_relflow.py cache_tokens $OUT/train_nlf_clips.txt $OUT/val_h2s_123.txt | tee $LOGS/hac_cache_tokens.log

echo "=== [4/5] TICKET 15: 6-ARM ORTHOGONAL ABLATION x 3 SEEDS (18 RUNS, STRICTLY TEXT-ONLY) ==="
RUNS=()
for SD in 0 1 2; do
  python $SRC/hac_relflow.py train "nsa_flat_s${SD}"      --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target nsa     --arch flat --rel-mode plain        --geom-w 0.0  --steps 2000 --seed $SD
  python $SRC/hac_relflow.py train "v3_flat_s${SD}"       --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target ours_v3 --arch flat --rel-mode plain        --geom-w 0.0  --steps 2000 --seed $SD
  python $SRC/hac_relflow.py train "v3_hac_s${SD}"        --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target ours_v3 --arch hac  --rel-mode plain        --geom-w 0.0  --steps 2000 --seed $SD
  python $SRC/hac_relflow.py train "v3_hac_geom_s${SD}"   --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target ours_v3 --arch hac  --rel-mode plain        --geom-w 0.35 --steps 2000 --seed $SD
  python $SRC/hac_relflow.py train "v3_hac_shuf_s${SD}"   --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target ours_v3 --arch hac  --rel-mode rel_shuffled --geom-w 0.35 --rel-cfg 1.25 --steps 2000 --seed $SD
  python $SRC/hac_relflow.py train "v3_hac_full_s${SD}"   --train-ids $OUT/train_nlf_clips.txt --val-ids $OUT/val_h2s_123.txt --target ours_v3 --arch hac  --rel-mode rel_full     --geom-w 0.35 --rel-cfg 1.25 --steps 2000 --seed $SD
  RUNS+=("nsa_flat_s${SD}" "v3_flat_s${SD}" "v3_hac_s${SD}" "v3_hac_geom_s${SD}" "v3_hac_shuf_s${SD}" "v3_hac_full_s${SD}")
done 2>&1 | tee $LOGS/hac_relflow_train18.log

echo "=== [5/5] NON-CIRCULAR HOLISTIC EVALUATION OF ALL 18 RUNS (UNSEEN SIGNERS 1-3) ==="
CUDA_VISIBLE_DEVICES="" python $SRC/hac_relflow.py eval "${RUNS[@]}" --pose-folder ours_v3 | tee $LOGS/audit_ticket15_hac_relflow.log
