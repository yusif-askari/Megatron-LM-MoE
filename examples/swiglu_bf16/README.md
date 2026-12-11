# SwiGLU in bf16 at 1.5B and 3B on CSCS Alps

Two full pretraining runs of the latent-MoE model with Megatron's built-in SwiGLU (`--swiglu`) in bf16, without the
emulated MXFP4 used in our other runs. They are the full-precision references for the MXFP4 SwiGLU runs. Each sbatch
file holds every Megatron argument and runs without our private launcher.

| file | model | nodes (GH200) | iterations | tokens |
|---|---|---|---|---|
| `train_swiglu_bf16_1.5b.sbatch` | 10 layers, hidden 768, 256 experts (top-8) | 8 | 42,037 | 44.1B |
| `train_swiglu_bf16_3b.sbatch` | 12 layers, hidden 1024, 256 experts (top-8) | 16 | 61,827 | 64.8B |

## How to run

From the root of a checkout of this branch:

```
sbatch --account=<your project> examples/swiglu_bf16/train_swiglu_bf16_1.5b.sbatch
sbatch --account=<your project> examples/swiglu_bf16/train_swiglu_bf16_3b.sbatch
```

The job uses the directory it was submitted from as the code directory. Each job saves a checkpoint and exits after
705 minutes, then submits the next job of the chain, which resumes from that checkpoint, until the last iteration is
reached. It also resubmits after a crash, as long as the crashed job saved a newer checkpoint. Slurm writes
`swiglu-bf16-<size>-<jobid>.out` and `.err` into the submit directory.

Checking the setup without starting a job:

```
DRY_RUN=1 bash examples/swiglu_bf16/train_swiglu_bf16_3b.sbatch   # prints the Megatron arguments
```

## Settings

Every setting is an environment variable read at submit time, e.g.
`FREEZE_GAMMA=0 sbatch --account=<project> examples/swiglu_bf16/train_swiglu_bf16_1.5b.sbatch`.

| variable | default | meaning |
|---|---|---|
| `OUT_DIR` | `/capstor/store/cscs/swissai/infra01/users/$USER/swiglu-bf16` | checkpoints, tensorboard, dataset cache, pip packages |
| `FREEZE_GAMMA` | 1 | 1 freezes the gain γ of the pre-MLP RMSNorm at 1, as in all our MXFP4 runs, 0 learns it |
| `NUM_WORKERS` | 8 | data-loader workers per GPU (changes how samples are read, not which samples a step sees) |
| `PERF` | 1 | the three speedups of our -perf runs (batched MuonMD step, fused output layer and cross entropy, cuBLASLt cache) |
| `CONTAINER` | `.../users/gfu/img/alps-pytorch2512-a139.toml` | CSCS container environment |
| `TOKENIZER`, `DATA_LIST`, `DATA_CACHE` | shared paths on /capstor | tokenizer, list of the 716 data shards, Megatron's index cache |
| `RUN_NAME`, `CKPT_DIR` | from the settings above | run name and checkpoint directory |
| `EXIT_INTERVAL`, `SAVE`, `RESUBMIT` | unset, 1, 1 | for short tests, e.g. `EXIT_INTERVAL=20 SAVE=0 RESUBMIT=0` |
| `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY` | unset, `swiglu-bf16`, unset | wandb is used only if `WANDB_API_KEY` is set |

Reading the data, tokenizer and container needs read access to `/capstor/store/cscs/swissai/infra01/`.

## The runs

Both runs use the same arguments as our MXFP4 SwiGLU runs at the same size except for the four `--mxfp4-*`
arguments, which are left out. The shared setup is as follows.

- Model. Latent MoE with 256 routed experts (top-8, sigmoid router), one shared expert, and a dense first layer.
  Attention uses sliding windows of 512 tokens with RoPE, except in the global-attention layers without position
  encoding (layers 6 and 10 at 1.5B, every 6th layer at 3B). The output of attention is gated, and the model uses sandwich RMSNorm.
- Optimizer. MuonMD (`--optimizer md_decoupling`) with weights on the hypersphere, learning rate decaying linearly
  without warmup to 1e-4. The learning rate is 1e-3 at 1.5B and 8.674e-4 at 3B.
- Data. Sequences of 8192 tokens, 128 sequences per step, from FineWeb-2-HQ (multilingual, 716 shards), seed 42.
  Each sample is seen at most once.
- Parallelism. Expert parallel 4 and data parallel over the rest, 2 sequences per GPU per micro-batch.

## Reference losses of the MXFP4 runs

The bf16 runs should start at the same loss and end slightly lower. The table lists the MXFP4 SwiGLU runs with γ
frozen, as single iterations for the first steps and as means over 100 iterations later on.

| iteration | 1.5B MXFP4 | 3B MXFP4 |
|---|---|---|
| 1 | 12.694 | 12.684 |
| 2 | 12.397 | 12.353 |
| 10 | 8.509 | 8.283 |
| 901–1,000 | 3.265 | 3.190 |
| 4,901–5,000 | 2.840 | 2.745 |
| 9,901–10,000 | 2.715 | 2.626 |
| 19,901–20,000 | 2.564 | 2.506 |
| 39,901–40,000 | 2.288 | 2.320 |
| last 100 | 2.261 (42,037) | 2.114 (61,827) |

## Time

On 16 nodes the 3B MXFP4 run took 0.93 s per iteration with the older code, and on 8 nodes the 1.5B MXFP4 run takes
about 0.8 s per iteration without data waits. bf16 skips the MXFP4 emulation, so both runs should be at least as fast.
That is about one 12-hour job for 1.5B and two for 3B. See `../split_pglu_l_1.5b/README.md` for the two data-read
issues we saw on Alps (slow steps with 1 data-loader worker, and a crash after a 9-minute file-system stall).
