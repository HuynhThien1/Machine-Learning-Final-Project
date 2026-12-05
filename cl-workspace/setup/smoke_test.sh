#!/usr/bin/env bash
# Group 14 - Task 1 "run 1 epoch of each method to verify the pipeline".
# Runs every method on every dataset for 1 epoch and only the first 2 tasks.
#
#   bash setup/smoke_test.sh  CODE_DIR  DATA_DIR  OUT_DIR  [datasets...]
#   e.g. bash setup/smoke_test.sh code data runs/smoke cifar10 cifar100 tiny-imagenet
#
# Env overrides: MEM (buffer, default 200), BSZ (default 512 for CCLIS/Co2L), NW (workers, default 2)
set -u
CODE=$(realpath "$1"); DATA=$(realpath "$2"); OUT=$(realpath -m "$3"); shift 3
DATASETS=${@:-cifar10 cifar100 tiny-imagenet}
MEM=${MEM:-200}; BSZ=${BSZ:-512}; NW=${NW:-2}
mkdir -p "$OUT"; SUMMARY="$OUT/summary.txt"; : > "$SUMMARY"

run() {  # name, workdir, command...
  local name=$1 wd=$2; shift 2
  local log="$OUT/$name.log"
  echo ">>> $name"
  ( cd "$wd" && "$@" ) > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "PASS  $name" | tee -a "$SUMMARY"
  else echo "FAIL  $name  (exit $rc, see $log)" | tee -a "$SUMMARY"; tail -5 "$log"; fi
}

for DS in $DATASETS; do
  case $DS in
    cifar10)       DF=$DATA/CIFAR10;  MM=seq-cifar10;    MMX="" ;;
    cifar100)      DF=$DATA/CIFAR100; MM=seq-cifar100;   MMX="--dataset_config 5tasks" ;;  # paper: 5 tasks x 20 cls
    tiny-imagenet) DF=$DATA/TINYIMG;  MM=seq-tinyimg;    MMX="" ;;
    *) echo "unknown dataset $DS"; continue ;;
  esac
  W=$OUT/work_$DS; mkdir -p "$W/cclis" "$W/co2l"

  # ---------------- CCLIS: representation learning (tasks 0-1, 1 epoch each) + linear eval on task 1
  run "cclis_${DS}_train" "$W/cclis" python "$CODE/CCLIS/CCLIS/main.py" \
      --dataset $DS --data_folder "$DF" --model resnet18 --mem_size $MEM --batch_size $BSZ \
      --epochs 1 --start_epoch 1 --end_task 1 --max_iter 1 --num_workers $NW \
      --learning_rate 1.0 --temp 0.5 --current_temp 0.2 --past_temp 0.1 \
      --distill_type PRD --distill_power 0.6 --cosine --seed 0
  CK=$(dirname "$(find "$W/cclis" -name 'last_weight_1.pth' | head -1)" 2>/dev/null)
  LG=$(dirname "$(find "$W/cclis" -name 'replay_indices_weight_1.npy' | head -1)" 2>/dev/null)
  run "cclis_${DS}_linear" "$W/cclis" python "$CODE/CCLIS/CCLIS/main_linear_buffer.py" \
      --dataset $DS --data_folder "$DF" --target_task 1 --epochs 1 --learning_rate 0.05 \
      --num_workers $NW --ckpt "$CK/" --logpt "$LG/"

  # ---------------- Co2L
  run "co2l_${DS}_train" "$W/co2l" python "$CODE/Co2L/main.py" \
      --dataset $DS --data_folder "$DF" --model resnet18 --mem_size $MEM --batch_size $BSZ \
      --epochs 1 --start_epoch 1 --end_task 1 --num_workers $NW \
      --learning_rate 0.5 --temp 0.5 --current_temp 0.2 --past_temp 0.01 --cosine
  CK=$(dirname "$(find "$W/co2l" -name 'last_random_1.pth' | head -1)" 2>/dev/null)
  LG=$(dirname "$(find "$W/co2l" -name 'replay_indices_random_1.npy' | head -1)" 2>/dev/null)
  run "co2l_${DS}_linear" "$W/co2l" python "$CODE/Co2L/main_linear_buffer.py" \
      --dataset $DS --data_folder "$DF" --target_task 1 --epochs 1 --learning_rate 1 \
      --num_workers $NW --ckpt "$CK/" --logpt "$LG/"

  # ---------------- Mammoth baselines: ER, DER, DER++ (debug_mode = few steps per epoch)
  for M in er der derpp; do
    EXTRA=""
    [ $M = der ]   && EXTRA="--alpha 0.3"
    [ $M = derpp ] && EXTRA="--alpha 0.1 --beta 0.5"
    run "mammoth_${M}_${DS}" "$CODE/mammoth" python main.py \
        --model $M --dataset $MM $MMX --buffer_size $MEM --lr 0.03 $EXTRA \
        --n_epochs 1 --stop_after 2 --debug_mode 1 --base_path "$DATA/" \
        --num_workers $NW --seed 0 --enable_other_metrics 1 \
        --results_path "$OUT/mammoth_results/"
  done
done
echo; echo "===== SUMMARY ($SUMMARY)"; cat "$SUMMARY"
