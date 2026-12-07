#!/bin/bash
# The generation evaluation of one checkpoint on the GPUs of one machine: one-chunk sample sets, ten-chunk rollouts,
# rollout scoring and the reports. The 8 logical shards are spread over the GPUs (shard s runs on GPU s mod #GPUs), so
# the window order within each shard, and hence the sampler noise, is the same for every model and GPU count.
#
#   CKPT=dualwm_118k.pt OUT=eval/dualwm DATA=/data/droid I3D=i3d_torchscript.pt bash scripts/eval/run_generation_eval.sh
#
# Optional: REF=eval/base (a run evaluated the same way, for paired differences), STAGES="sets rollouts score report",
# FEEDBACK=damped|chain|forecast|none, BAND=1,20|none, NUM_WINDOWS=256, EVAL_SEED=42, GPUS="0 1 2 3".
set -uo pipefail
cd "$(dirname "$0")/../.."
CKPT=${CKPT:?}; OUT=${OUT:?}; DATA=${DATA:?}
STAGES=${STAGES:-sets rollouts score report}; NS=8
GPUS=(${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}); NG=${#GPUS[@]}
COMMON=(--ckpt_path "$CKPT" --packed_root "$DATA/droid_packed" --meta_dir "$DATA/meta" --num_shards $NS
        --num_windows "${NUM_WINDOWS:-256}" --eval_seed "${EVAL_SEED:-42}" --feedback "${FEEDBACK:-damped}" --band "${BAND:-1,20}")
mkdir -p "$OUT/logs"
over_gpus() {          # over_gpus <name> <command...>: the shard index replaces SHARD
  local name=$1; shift
  for gi in $(seq 0 $((NG - 1))); do
    ( for ((s = gi; s < NS; s += NG)); do
        CUDA_VISIBLE_DEVICES=${GPUS[$gi]} "${@//SHARD/$s}" > "$OUT/logs/${name}_$s.log" 2>&1
        echo "[eval] $name shard $s rc=$?"
      done ) &
  done
  wait
}
[[ " $STAGES " == *" sets "* ]] && over_gpus sets python scripts/eval/sample_sets.py "${COMMON[@]}" --shard_idx SHARD \
    --output_dir "$OUT/sets" --n_samples 8
[[ " $STAGES " == *" rollouts "* ]] && over_gpus rollouts python scripts/eval/rollouts.py "${COMMON[@]}" --shard_idx SHARD \
    --output_dir "$OUT/rollouts" --n_chunks 10
[[ " $STAGES " == *" score "* ]] && over_gpus score python scripts/eval/score_rollouts.py --dumps "$OUT/rollouts" \
    --out "$OUT/rollout_scores" --shard_idx SHARD --num_shards $NS --i3d_weights "${I3D:?set I3D=<i3d_torchscript.pt>}" \
    ${INCEPTION:+--inception_weights "$INCEPTION"}
if [[ " $STAGES " == *" report "* ]]; then
  python scripts/eval/report.py sets "$OUT/sets" ${REF:+--ref "$REF/sets"} > "$OUT/logs/report_sets.log" 2>&1
  python scripts/eval/report.py rollouts "$OUT/rollout_scores" ${REF:+--ref "$REF/rollout_scores"} \
      > "$OUT/logs/report_rollouts.log" 2>&1
  echo "[eval] reports: $OUT/sets/report*.md, $OUT/rollout_scores/report*.md"
fi
