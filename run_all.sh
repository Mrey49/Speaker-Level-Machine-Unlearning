#!/usr/bin/env bash
# Full reproduction. Usage: VCTK=/path/to/VCTK-Corpus-0.92 bash run_all.sh
# Optional: SUBSET=150 (utts per speaker, much faster), EPOCHS=25, GPUS=2
set -euo pipefail
: "${VCTK:?set VCTK to the VCTK-Corpus-0.92 directory}"
EPOCHS=${EPOCHS:-25}
SUBSET=${SUBSET:-0}
METHODS="finetune ga random_label bad_t scrub duck said"

python prepare_data.py --vctk "$VCTK" --out data --max_utts_per_spk "$SUBSET"

# reference models (run on two GPUs in parallel if you have them)
CUDA_VISIBLE_DEVICES=0 python train_asr.py --mode original --epochs "$EPOCHS" &
CUDA_VISIBLE_DEVICES=${GOLD_GPU:-0} python train_asr.py --mode gold --epochs "$EPOCHS" &
wait

python train_speaker_head.py                      # 15 epochs, lr 3e-4, layer 6, frozen encoder
python eval.py --model runs/original --name original
python eval.py --model runs/gold --name gold

for m in $METHODS; do
  python unlearn.py --method "$m" --epochs "$EPOCHS"
  python eval.py --model "runs/unlearn/$m" --name "$m"
done
python make_report.py