#!/usr/bin/env bash
# Group 14 - full run of ONE method on ONE dataset with ONE buffer size.
# Every member runs a different job on their own Colab/Kaggle account; results go to a shared folder.
#
#   bash setup/run_full.sh METHOD DATASET MEM CODE_DIR DATA_DIR RUNS_DIR
#     METHOD  : cclis | co2l | er | der | derpp
#     DATASET : cifar10 | cifar100 | tiny-imagenet
#     MEM     : 200 | 500
#
# RESUME: if Colab disconnects, run the SAME command again. Finished tasks / linear evals are
# detected from the files already written in RUNS_DIR and are not repeated.
#
# Env overrides (defaults = paper settings):
#   START_EPOCH  epochs of the 1st task   (CCLIS/Co2L, default 500)
#   EPOCHS       epochs of the later tasks (CCLIS/Co2L, default 100 CIFAR / 50 Tiny)
#   LIN_EPOCHS   linear-eval epochs        (CCLIS/Co2L, default 100)
#   LIN_ALL=1    linear eval after EVERY task (needed for Average Forgetting); 0 = last task only
#   MM_EPOCHS    epochs per task for ER/DER/DER++ (default: DER paper best_args)
#   BSZ          batch size CCLIS/Co2L (default 512)   NW  dataloader workers (default 2)
#   SEED         default 0                              EXTRA  extra args for the training script
set -u
METHOD=$1; DS=$2; MEM=$3
CODE=$(realpath "$4"); DATA=$(realpath "$5"); RUNS=$(realpath -m "$6")
SEED=${SEED:-0}; BSZ=${BSZ:-512}; NW=${NW:-2}; LIN_ALL=${LIN_ALL:-1}; LIN_EPOCHS=${LIN_EPOCHS:-100}
EXTRA=${EXTRA:-}

case $DS in
  cifar10)       DF=$DATA/CIFAR10;  MM=seq-cifar10;  MMX="";                         T=5;  DEF_EP=100 ;;
  cifar100)      DF=$DATA/CIFAR100; MM=seq-cifar100; MMX="--dataset_config 5tasks";  T=5;  DEF_EP=100 ;;
  tiny-imagenet) DF=$DATA/TINYIMG;  MM=seq-tinyimg;  MMX="";                         T=10; DEF_EP=50 ;;
  *) echo "unknown dataset $DS"; exit 2 ;;
esac
START_EPOCH=${START_EPOCH:-500}; EPOCHS=${EPOCHS:-$DEF_EP}

RUN=$RUNS/full/${METHOD}_${DS}_m${MEM}_s${SEED}
mkdir -p "$RUN"
LOG=$RUN/run.log
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# remember the settings of this run (and refuse to silently mix two different settings in one folder)
case $METHOD in   # only the settings that matter for this method
  cclis|co2l) CFG="method=$METHOD dataset=$DS mem=$MEM seed=$SEED bsz=$BSZ start_epoch=$START_EPOCH epochs=$EPOCHS lin_epochs=$LIN_EPOCHS extra=$EXTRA" ;;
  *)          CFG="method=$METHOD dataset=$DS mem=$MEM seed=$SEED mm_epochs=${MM_EPOCHS:-default} extra=$EXTRA" ;;
esac
if [ -f "$RUN/config.txt" ] && [ "$(cat "$RUN/config.txt")" != "$CFG" ]; then
  echo "ERROR: $RUN was started with different settings:"; echo "  old: $(cat "$RUN/config.txt")"; echo "  new: $CFG"
  echo "Use the old settings to resume, or another SEED / delete the folder to start over."; exit 3
fi
echo "$CFG" > "$RUN/config.txt"
if [ -f "$RUN/DONE" ]; then say "already finished: $RUN"; cat "$RUN/DONE"; exit 0; fi
say "=== $CFG"

# ------------------------------------------------------------------ CCLIS / Co2L
contrastive() {
  local name=$1 policy=$2 main=$3 linear=$4 lin_lr=$5; shift 5
  local W=$RUN/work; mkdir -p "$W"
  # last task whose model is saved (= finished)
  local last=-1 t
  for ((t=0; t<T; t++)); do
    [ -n "$(find "$W" -name "last_${policy}_${t}.pth" -size +0 2>/dev/null | head -1)" ] && last=$t
  done
  if [ $last -lt $((T-1)) ]; then
    local resume=""; [ $last -ge 0 ] && resume="--resume_target_task $last"
    say "$name: training tasks $((last+1))..$((T-1)) ${resume:+(resuming after task $last)}"
    ( cd "$W" && python "$main" --dataset $DS --data_folder "$DF" --model resnet18 \
        --mem_size $MEM --batch_size $BSZ --num_workers $NW \
        --epochs $EPOCHS --start_epoch $START_EPOCH --cosine $resume "$@" $EXTRA ) >> "$LOG" 2>&1 \
      || { say "$name: TRAINING FAILED (see run.log)"; tail -20 "$LOG"; exit 1; }
  fi
  say "$name: training done"
  local CK; CK=$(dirname "$(find "$W" -name "last_${policy}_$((T-1)).pth" | head -1)")
  local LGD; LGD=$(dirname "$(find "$W" -name "replay_indices_${policy}_$((T-1)).npy" | head -1)")
  local first=$((T-1)); [ "$LIN_ALL" = 1 ] && first=0
  for ((t=first; t<T; t++)); do
    if [ -f "$CK/acc_buffer_${t}.txt" ]; then say "$name: linear eval task $t already done"; continue; fi
    say "$name: linear eval after task $t ($LIN_EPOCHS epochs)"
    ( cd "$W" && python "$linear" --dataset $DS --data_folder "$DF" --target_task $t \
        --epochs $LIN_EPOCHS --learning_rate $lin_lr --num_workers $NW \
        --ckpt "$CK/" --logpt "$LGD/" ) >> "$LOG" 2>&1 \
      || { say "$name: LINEAR EVAL task $t FAILED (see run.log)"; tail -20 "$LOG"; exit 1; }
    say "$name: task $t -> $(sed -n 2p "$CK/acc_buffer_${t}.txt")  (Class-IL Task-IL)"
  done
  echo "$CK" > "$RUN/ckpt_dir.txt"
}

# ------------------------------------------------------------------ ER / DER / DER++ (Mammoth)
mammoth() {
  local args=$1 ep=$2
  local CKD=$RUN/checkpoints; mkdir -p "$CKD"
  local last=-1 f t loadf=""
  for ((t=0; t<T; t++)); do
    f=$(ls -t "$CKD"/g14_*_"$t".pt 2>/dev/null | head -1)
    [ -n "$f" ] && { last=$t; loadf=$f; }
  done
  if [ $last -ge $((T-1)) ]; then say "$METHOD: all tasks already trained"; return; fi
  local resume=""
  [ $last -ge 0 ] && resume="--loadcheck $loadf --start_from $((last+1))" && say "$METHOD: resuming after task $last"
  say "$METHOD: training ($ep epochs/task)"
  ( cd "$CODE/mammoth" && python main.py --model $METHOD --dataset $MM $MMX --buffer_size $MEM \
      $args --n_epochs $ep --batch_size 32 --minibatch_size 32 --seed $SEED --num_workers $NW \
      --base_path "$DATA/" --results_path "$RUN/results/" --checkpoint_path "$CKD/" \
      --savecheck task --ckpt_name g14 --enable_other_metrics 1 --non_verbose 1 $resume $EXTRA ) >> "$LOG" 2>&1 \
    || { say "$METHOD: TRAINING FAILED (see run.log)"; tail -20 "$LOG"; exit 1; }
}

# best hyper-parameters from Mammoth's utils/best_args.py (DER paper); seq-cifar100 only has buffer 500 -> reused for 200
mm_hparams() {
  case "$METHOD/$DS/$MEM" in
    er/tiny-imagenet/500)       echo "--lr 0.03" ;;
    er/*)                       echo "--lr 0.1" ;;
    der/cifar10/*|der/cifar100/*) echo "--lr 0.03 --alpha 0.3" ;;
    der/tiny-imagenet/*)        echo "--lr 0.03 --alpha 0.1" ;;
    derpp/cifar10/200|derpp/cifar100/*) echo "--lr 0.03 --alpha 0.1 --beta 0.5" ;;
    derpp/cifar10/500|derpp/tiny-imagenet/500) echo "--lr 0.03 --alpha 0.2 --beta 0.5" ;;
    derpp/tiny-imagenet/200)    echo "--lr 0.03 --alpha 0.1 --beta 1.0" ;;
  esac
}

case $METHOD in
  cclis)
    contrastive CCLIS weight "$CODE/CCLIS/CCLIS/main.py" "$CODE/CCLIS/CCLIS/main_linear_buffer.py" 0.05 \
      --learning_rate 1.0 --temp 0.5 --current_temp 0.2 --past_temp 0.1 --distill_type PRD --distill_power 0.6 --seed $SEED ;;
  co2l)
    contrastive Co2L random "$CODE/Co2L/main.py" "$CODE/Co2L/main_linear_buffer.py" 1 \
      --learning_rate 0.5 --temp 0.5 --current_temp 0.2 --past_temp 0.01 --trial $SEED ;;  # Co2L has no --seed
  er|der|derpp)
    DEF_MM=50; [ $DS = tiny-imagenet ] && DEF_MM=100
    mammoth "$(mm_hparams)" "${MM_EPOCHS:-$DEF_MM}" ;;
  *) echo "unknown method $METHOD"; exit 2 ;;
esac

say "=== FINISHED $METHOD $DS buffer $MEM"
date > "$RUN/DONE"
