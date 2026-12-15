#!/usr/bin/env bash
# Group 14 - Task 1 "run 1 epoch of each method to verify the pipeline".
# Each method x dataset is a separate run: 1 epoch, first 2 tasks only.
#
#   bash setup/smoke_test.sh  CODE_DIR  DATA_DIR  OUT_DIR  [datasets...]
#   e.g. METHODS="cclis co2l" bash setup/smoke_test.sh code data runs/smoke cifar10
#
# Env:
#   METHODS  which methods to run (default: "cclis co2l er der derpp")
#   MEM      buffer size (default 200)     BSZ  batch size for CCLIS/Co2L (default 512)
#   NW       dataloader workers (default 2)
#   FORCE=1  re-run runs that already PASSED (by default they are skipped, so after a Colab
#            disconnect you can simply run the same cell again and it continues where it stopped)
set -u
CODE=$(realpath "$1"); DATA=$(realpath "$2"); OUT=$(realpath -m "$3"); shift 3
DATASETS=${@:-cifar10 cifar100 tiny-imagenet}
METHODS=${METHODS:-cclis co2l er der derpp}
MEM=${MEM:-200}; BSZ=${BSZ:-512}; NW=${NW:-2}; FORCE=${FORCE:-0}
ST="$OUT/status"; mkdir -p "$ST"

want() { [[ " $METHODS " == *" $1 "* ]]; }

run() {  # name, workdir, command...
  local name=$1 wd=$2; shift 2
  local log="$OUT/$name.log"
  if [ "$FORCE" != 1 ] && grep -qs "^PASS" "$ST/$name"; then
    echo "SKIP  $name (already PASS)"; return 0; fi
  echo ">>> $name   ($(date +%H:%M:%S))"
  local t0=$SECONDS
  ( cd "$wd" && "$@" ) > "$log" 2>&1
  local rc=$? dt=$((SECONDS - t0))
  if [ $rc -eq 0 ]; then echo "PASS  $name  (${dt}s)" | tee "$ST/$name"
  else echo "FAIL  $name  (exit $rc after ${dt}s, see $log)" | tee "$ST/$name"; tail -15 "$log"; fi
  return $rc
}

missing() {  # name, reason
  echo "FAIL  $1  ($2)" | tee "$ST/$1"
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
  if want cclis; then
    run "cclis_${DS}_train" "$W/cclis" python "$CODE/CCLIS/CCLIS/main.py" \
        --dataset $DS --data_folder "$DF" --model resnet18 --mem_size $MEM --batch_size $BSZ \
        --epochs 1 --start_epoch 1 --end_task 1 --max_iter 1 --num_workers $NW \
        --learning_rate 1.0 --temp 0.5 --current_temp 0.2 --past_temp 0.1 \
        --distill_type PRD --distill_power 0.6 --cosine --seed 0
    CK=$(find "$W/cclis" -name 'last_weight_1.pth' | head -1)
    LG=$(find "$W/cclis" -name 'replay_indices_weight_1.npy' | head -1)
    if [ -n "$CK" ] && [ -n "$LG" ]; then
      run "cclis_${DS}_linear" "$W/cclis" python "$CODE/CCLIS/CCLIS/main_linear_buffer.py" \
          --dataset $DS --data_folder "$DF" --target_task 1 --epochs 1 --learning_rate 0.05 \
          --num_workers $NW --ckpt "$(dirname "$CK")/" --logpt "$(dirname "$LG")/"
    else missing "cclis_${DS}_linear" "no checkpoint: cclis_${DS}_train did not finish"; fi
  fi

  # ---------------- Co2L
  if want co2l; then
    run "co2l_${DS}_train" "$W/co2l" python "$CODE/Co2L/main.py" \
        --dataset $DS --data_folder "$DF" --model resnet18 --mem_size $MEM --batch_size $BSZ \
        --epochs 1 --start_epoch 1 --end_task 1 --num_workers $NW \
        --learning_rate 0.5 --temp 0.5 --current_temp 0.2 --past_temp 0.01 --cosine
    CK=$(find "$W/co2l" -name 'last_random_1.pth' | head -1)
    LG=$(find "$W/co2l" -name 'replay_indices_random_1.npy' | head -1)
    if [ -n "$CK" ] && [ -n "$LG" ]; then
      run "co2l_${DS}_linear" "$W/co2l" python "$CODE/Co2L/main_linear_buffer.py" \
          --dataset $DS --data_folder "$DF" --target_task 1 --epochs 1 --learning_rate 1 \
          --num_workers $NW --ckpt "$(dirname "$CK")/" --logpt "$(dirname "$LG")/"
    else missing "co2l_${DS}_linear" "no checkpoint: co2l_${DS}_train did not finish"; fi
  fi

  # ---------------- Mammoth baselines: ER, DER, DER++ (debug_mode = few steps per epoch)
  for M in er der derpp; do
    want $M || continue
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

echo; echo "===== SUMMARY so far (all runs in $ST)"
cat "$ST"/* 2>/dev/null | sort -k2
echo "PASS: $(cat "$ST"/* 2>/dev/null | grep -c '^PASS') / FAIL: $(cat "$ST"/* 2>/dev/null | grep -c '^FAIL')"
