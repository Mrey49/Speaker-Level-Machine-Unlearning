#!/usr/bin/env bash
# Reproducible local workflow. Requires VCTK 0.92, Python dependencies and at least one GPU.
set -euo pipefail
: "${VCTK:?Set VCTK to your VCTK-Corpus-0.92 directory}"
EPOCHS=${EPOCHS:-8}
SUBSET=${SUBSET:-100}
UNLEARN_EPOCHS=${UNLEARN_EPOCHS:-4}
WORKERS=${WORKERS:-2}
METHODS=${METHODS:-"finetune ga random_label bad_t scrub duck said"}
export WORK=${WORK:-.}

python prepare_data.py --vctk "$VCTK" --out "$WORK/data" --max_utts_per_spk "$SUBSET" --workers "$WORKERS"

# Training in parallel on a single GPU can exhaust memory; parallelise only when requested.
if [ "${GPUS:-1}" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=0 python train_asr.py --mode original --epochs "$EPOCHS" --workers "$WORKERS" &
  pid_a=$!
  CUDA_VISIBLE_DEVICES=1 python train_asr.py --mode gold --epochs "$EPOCHS" --workers "$WORKERS" &
  pid_b=$!
  wait "$pid_a"
  wait "$pid_b"
else
  python train_asr.py --mode original --epochs "$EPOCHS" --workers "$WORKERS"
  python train_asr.py --mode gold --epochs "$EPOCHS" --workers "$WORKERS"
fi

python train_speaker_head.py --workers "$WORKERS"
for mode in original gold; do
  python eval.py --model "$WORK/runs/$mode" --name "$mode" --workers "$WORKERS"
  python eval.py --model "$WORK/runs/$mode" --name "${mode}_spk" --mia_split speaker --skip_wer --workers "$WORKERS"
done

for method in $METHODS; do
  python unlearn.py --method "$method" --epochs "$UNLEARN_EPOCHS" --workers "$WORKERS"
  python eval.py --model "$WORK/runs/unlearn/$method" --name "$method" --workers "$WORKERS"
done
python make_report.py
