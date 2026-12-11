#!/bin/bash
# 1.5B latent-MoE run with the split PGLU-L gate (--exp-gate exp_pglu_l) on CSCS Alps (GH200), from scratch.
# Same model, data, optimizer and settings as job 4109615 (wandb run
# ...-pglu-l-mxfp4all_linear-alto-alto-bf16self_attention-latent_proj-gamma1premlp-perf), launched without the
# private launcher framework. See README.md in this directory.
#
#   cd <this repository>            # the job uses $SLURM_SUBMIT_DIR as the code directory
#   sbatch examples/split_pglu_l_1.5b/train_split_pglu_l_1.5b.sbatch
#   DRY_RUN=1 bash examples/split_pglu_l_1.5b/train_split_pglu_l_1.5b.sbatch   # print the Megatron arguments only
#
# Every variable in the "settings" block can be overridden from the environment at submit time, e.g.
#   OUT_DIR=/capstor/scratch/cscs/$USER/split-pglu-l sbatch --account=<project> examples/.../train_split_pglu_l_1.5b.sbatch
#
#SBATCH --job-name=split-pglu-l-1.5b
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=36
#SBATCH --mem=800G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

# ── settings ──────────────────────────────────────────────────────────────────────────────────────────────────
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}                     # checkout of this branch
HERE=$REPO_DIR/examples/split_pglu_l_1.5b
OUT_DIR=${OUT_DIR:-/capstor/store/cscs/swissai/infra01/users/$USER/split-pglu-l-1.5b}   # checkpoints, logs, caches
CONTAINER=${CONTAINER:-/capstor/store/cscs/swissai/infra01/users/gfu/img/alps-pytorch2512-a139.toml}  # CSCS EDF
TOKENIZER=${TOKENIZER:-/capstor/store/cscs/swissai/infra01/users/yaskari/1.5b-large-scale/assets/apertus-mul-200k-tokenizer}
DATA_LIST=${DATA_LIST:-$HERE/train_data_paths.txt}                   # 716 shard prefixes, one per line
DATA_CACHE=${DATA_CACHE:-$OUT_DIR/cache/dataset}                      # Megatron's dataset index cache
RUN_NAME=${RUN_NAME:-1.5b-moe-256e-latent-swa15-nope-pglu-l-muonmd-lr1e-3-mxfp4fc12-gamma1premlp-perf}
CKPT_DIR=${CKPT_DIR:-$OUT_DIR/ckpts/$RUN_NAME}
# 1 in job 4109615. Data-loader workers change only how samples are read, not which samples a step sees.
# With 1 worker, reads from /capstor made 10-30 % of steps take 2-5 s (see README.md); 4 or 8 workers remove most of that.
NUM_WORKERS=${NUM_WORKERS:-8}
PERF=${PERF:-1}                       # 1 = the three speedups job 4109615 used (batched MD step, fused CE, cuBLASLt cache)
EXIT_MINUTES=${EXIT_MINUTES:-705}     # save and exit before the 12 h limit
RESUBMIT=${RESUBMIT:-1}               # 1 = submit the next job until the last iteration is reached
MAX_RESUBMITS=${MAX_RESUBMITS:-20}
EXIT_INTERVAL=${EXIT_INTERVAL:-}      # e.g. 30 for a short test (then also SAVE=0)
SAVE=${SAVE:-1}                       # 0 = no checkpoints (tests)
TARGET_ITERS=42037                    # --train-samples 5380736 / --global-batch-size 128
# wandb: set WANDB_API_KEY (and WANDB_PROJECT, optionally WANDB_ENTITY) to log there; unset = wandb off.
WANDB_PROJECT=${WANDB_PROJECT:-split-pglu-l-1.5b}

# ── Megatron arguments (identical to job 4109615 apart from paths, --num-workers and wandb) ───────────────────
ARGS=(
    --transformer-impl transformer_engine --main-grads-dtype fp32
    # model: 10 layers (1 dense + 9 latent MoE), hidden 768, 6 heads, GQA 3, SWA 512 with NoPE on global layers
    --num-layers 10 --hidden-size 768 --ffn-hidden-size 1920 --num-attention-heads 6
    --group-query-attention --num-query-groups 3 --max-position-embeddings 8192
    --position-embedding-type rope --rotary-base 10000 --make-vocab-size-divisible-by 128
    --normalization RMSNorm --qk-layernorm --untie-embeddings-and-output-weights --attention-backend auto
    --seq-length 8192 --scale-embeddings-by-sqrt-hidden --residual-output-scaling
    --window-size "(512,0)" --window-attn-skip-freq "([1,1,1,1,1,0]+[1,1,1,0])" --no-rope-freq "([0,0,0,0,0,1]+[0,0,0,1])"
    --log-muon-gains --log-muon-sparsity --log-muon-per-layer --muon-sparsity-thresholds 1e-8 1e-12
    --muon-log-interval 50 --attention-output-gate
    # the gate under test: split PGLU-L (megatron/core/exp_gates.py)
    --exp-gate exp_pglu_l --log-glu-stats --glu-stats-interval 1000
    --sandwich-norm --distributed-timeout-minutes 180
    # emulated MXFP4 (ALTO scale rule and recipe) on fc1/fc2 only; attention and latent projections stay bf16
    --mxfp4-emulate all_linear --mxfp4-scale-rule alto --mxfp4-recipe alto --mxfp4-skip self_attention,latent_proj
    # MoE: 256 experts, top-8, shared expert, latent 384, expert parallel 4
    --num-experts 256 --moe-router-topk 8 --moe-ffn-hidden-size 448 --moe-shared-expert-intermediate-size 448
    --moe-latent-size 384 --moe-layer-freq "([0]*1+[1]*9)" --moe-router-score-function sigmoid
    --moe-router-topk-scaling-factor 2.5 --moe-router-dtype fp32 --moe-router-load-balancing-type quantile_balancing
    --moe-aux-loss-coeff 1e-3 --moe-grouped-gemm --moe-permute-fusion --moe-token-dispatcher-type alltoall
    --moe-per-layer-logging
    # 42,037 iterations of 128 x 8192 tokens = 44.1B tokens
    --micro-batch-size 2 --global-batch-size 128 --train-samples 5380736 --exit-duration-in-mins "$EXIT_MINUTES"
    --log-interval 1 --eval-interval 5380736 --eval-iters 0
    # MuonMD optimizer (md_decoupling)
    --optimizer md_decoupling --dataloader-type single --manual-gc --manual-gc-interval 100
    --log-memory-interval 20 --log-device-memory-used --cross-entropy-loss-fusion --disable-bias-linear
    --no-create-attention-mask-in-dataloader --attention-dropout 0.0 --hidden-dropout 0.0 --weight-decay 0.0
    --adam-beta1 0.9 --adam-beta2 0.95 --no-check-for-nan-in-loss-and-grad --matrix-lr 1e-2 --gains-lr 1e-3
    --min-lr-mode absolute --use-orthogonal-updates --muon-coefficient-type polar_express --muon-scale-mode shape_up
    --muon-router-scale-mode none --muon-momentum 0.95 --muon-use-nesterov --hypersphere-mode row
    --hypersphere-embedding-mode row --hypersphere-router-mode row --hypersphere-radius-mode fan_in
    --md-router-use-orthogonal-updates True --hypersphere-gains-mode rowcol --hypersphere-gains-mode-router rowcol
    --hypersphere-gains-mode-embedding none --gain-parametrization softplus
    --lr 1e-3 --min-lr 1e-4 --lr-decay-style linear --lr-warmup-samples 0 --seed 42 --init-method-std 0.0360844 --bf16
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size 4 --use-layer-wise-distributed-optimizer --overlap-grad-reduce
    --ckpt-format torch_dist
    --log-throughput --log-progress --log-memory-to-tensorboard --log-params-norm
    --tensorboard-dir "$OUT_DIR/tensorboard/$RUN_NAME" --tensorboard-log-interval 1 --log-timers-to-tensorboard
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER"
    --data-args-path "$DATA_LIST" --split 100,0,0 --data-cache-path "$DATA_CACHE" --num-workers "$NUM_WORKERS"
)
if [ "$SAVE" = 1 ]; then
    ARGS+=(--save "$CKPT_DIR" --load "$CKPT_DIR" --save-interval 3600)
fi
[ -n "$EXIT_INTERVAL" ] && ARGS+=(--exit-interval "$EXIT_INTERVAL")
if [ -n "${WANDB_API_KEY:-}" ]; then
    ARGS+=(--wandb-project "$WANDB_PROJECT" --wandb-exp-name "$RUN_NAME" --wandb-save-dir "$OUT_DIR/wandb")
    [ -n "${WANDB_ENTITY:-}" ] && ARGS+=(--wandb-entity "$WANDB_ENTITY")
else
    export WANDB_MODE=disabled
fi

if [ -n "${DRY_RUN:-}" ]; then printf '%s\n' "${ARGS[@]}"; exit 0; fi

# ── environment (as set by the launcher for job 4109615) ──────────────────────────────────────────────────────
# Gain of the pre-MLP RMSNorm frozen at 1 ("gamma1premlp"); read by megatron/training.
export NORM_FREEZE=pre_mlp_layernorm.weight,mlp.linear_fc1.layer_norm_weight
# Skip registering each checkpoint as a wandb artifact (the wandb rank died with SIGBUS right after saves on Alps).
export MEGATRON_WANDB_CKPT_ARTIFACT=${MEGATRON_WANDB_CKPT_ARTIFACT:-0}
if [ "$PERF" = 1 ]; then
    export MD_BATCHED_STEP=1 MEGATRON_FUSED_LINEAR_CE=1 CUBLASLT_HEURISTICS_CACHE_CAPACITY=1048576
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_CPP_LOG_LEVEL=WARNING TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
export OMP_NUM_THREADS=18 NUMEXPR_NUM_THREADS=18 NUMEXPR_MAX_THREADS=512 TOKENIZERS_PARALLELISM=false
PKG_DIR=$OUT_DIR/packages
mkdir -p "$OUT_DIR" "$DATA_CACHE" "$PKG_DIR" "$OUT_DIR/tensorboard" "$CKPT_DIR"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
SRUN=(srun --mpi=pmix --network=disable_rdzv_get --environment="$CONTAINER")

echo "START $(date)  job $SLURM_JOB_ID  nodes $SLURM_JOB_NODELIST"
echo "code: $REPO_DIR @ $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')  out: $OUT_DIR"
START_ITER=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)

# wandb and omegaconf into $PKG_DIR once (the image has Megatron's other dependencies, incl. emerging_optimizers)
if [ ! -f "$PKG_DIR/.installed" ]; then
    "${SRUN[@]}" --nodes=1 --ntasks=1 bash -c "set -e; pip install --quiet --target='$PKG_DIR' wandb omegaconf; \
        python3 -c 'import emerging_optimizers' 2>/dev/null || pip install --quiet --no-deps --target='$PKG_DIR' \
        'git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0'; touch '$PKG_DIR/.installed'"
fi

ENV_SETUP="export MASTER_ADDR=$MASTER_ADDR MASTER_PORT=25678 RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS \
LOCAL_RANK=\$SLURM_LOCALID LOCAL_WORLD_SIZE=$SLURM_NTASKS_PER_NODE PYTHONPATH=$REPO_DIR:$PKG_DIR \
TMPDIR=/tmp/$USER-$SLURM_JOB_ID TRITON_CACHE_DIR=/tmp/$USER-jit-$SLURM_JOB_ID/triton \
TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-jit-$SLURM_JOB_ID/inductor; \
mkdir -p \$TMPDIR \$TRITON_CACHE_DIR \$TORCHINDUCTOR_CACHE_DIR; cd $REPO_DIR"
RC=0
"${SRUN[@]}" -lu --cpus-per-task "$SLURM_CPUS_PER_TASK" --wait 120 \
    bash -c "$ENV_SETUP; python3 $REPO_DIR/pretrain_gpt.py ${ARGS[*]@Q}" || RC=$?
echo "END $(date)  srun exit $RC"

# ── next job ──────────────────────────────────────────────────────────────────────────────────────────────────
# Resubmits after a clean exit (time limit) and after a crash, as long as this job saved a newer checkpoint.
# (Job 4109615 crashed once when a data-loader worker died after a 9-minute stall of the file system.)
ITER=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
N=${RESUBMIT_COUNT:-0}
ACCOUNT=${SLURM_JOB_ACCOUNT:-infra01}
if [ "$SAVE" = 1 ] && [ "$RESUBMIT" = 1 ] && [ -z "$EXIT_INTERVAL" ] && [ "$ITER" -lt "$TARGET_ITERS" ]; then
    if [ "$ITER" -gt "$START_ITER" ] && [ "$N" -lt "$MAX_RESUBMITS" ]; then
        echo ">>> checkpoint at iteration $ITER of $TARGET_ITERS: submitting the next job ($((N + 1))/$MAX_RESUBMITS)"
        ( for v in $(compgen -e | grep -E '^(SLURM_|SBATCH_|SRUN_)'); do unset "$v"; done
          cd "$REPO_DIR" && RESUBMIT_COUNT=$((N + 1)) sbatch --account="$ACCOUNT" \
              "$HERE/train_split_pglu_l_1.5b.sbatch" )
    else
        echo ">>> no new checkpoint (iteration $ITER, started at $START_ITER) or resubmit limit reached: not resubmitting"
    fi
fi
exit "$RC"
