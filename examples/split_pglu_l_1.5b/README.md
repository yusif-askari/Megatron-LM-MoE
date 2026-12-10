# 1.5B latent MoE with the split PGLU-L gate, MXFP4 fc1/fc2, on Alps

This directory reproduces the 1.5B run with the split PGLU-L gate (`--exp-gate exp_pglu_l`, defined in
`megatron/core/exp_gates.py`) from scratch on CSCS Alps. The run trains 42,037 iterations of 128 sequences of 8,192
tokens (44.1B tokens) on 8 GH200 nodes. With 8 data-loader workers one iteration takes about 0.7 s, so the run needs
roughly 8–9 hours of training plus start-up per job, and fits into one or two 12-hour jobs.

The branch holds exactly the code of the reference job 4109615 (Alps, December 2026), i.e. the experimental-gate
branch plus three speedups (batched MuonMD step, fused output layer and cross entropy, cuBLASLt heuristics cache).
`train_split_pglu_l_1.5b.sbatch` is self-contained. It does not need the `_research` submodule (a private launcher)
and passes the same Megatron arguments and environment as the launcher did for 4109615.

## How to run

```bash
git clone -b split-pglu-l-1.5b-run https://github.com/yusif-askari/Megatron-LM-MoE.git
cd Megatron-LM-MoE
sbatch --account=<your project> examples/split_pglu_l_1.5b/train_split_pglu_l_1.5b.sbatch
```

Submit from the repository root, because the job uses the submit directory as the code directory. The job writes
`split-pglu-l-1.5b-<jobid>.out` there. When a job ends before the last iteration (time limit or crash) and it saved
a newer checkpoint, it submits the next job itself (at most 20 times, `RESUBMIT=0` turns this off).

Settings are variables at the top of the sbatch and can be overridden at submit time.

| variable | default | meaning |
|---|---|---|
| `OUT_DIR` | `/capstor/store/cscs/swissai/infra01/users/$USER/split-pglu-l-1.5b` | checkpoints, tensorboard, dataset index cache, pip packages |
| `CONTAINER` | `.../users/gfu/img/alps-pytorch2512-a139.toml` | CSCS EDF of the NGC PyTorch 25.12 image used by 4109615 |
| `TOKENIZER` | `.../users/yaskari/1.5b-large-scale/assets/apertus-mul-200k-tokenizer` | Apertus 200k tokenizer (only its vocabulary size is used) |
| `DATA_LIST` | `train_data_paths.txt` in this directory | the 716 pre-tokenized shards of the FineWeb-2 HQ mul_200k blend on /capstor |
| `NUM_WORKERS` | 8 | data-loader workers per GPU (4109615 used 1, see below) |
| `PERF` | 1 | 1 enables the three speedups 4109615 used, 0 runs without them (slower, same loss) |
| `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY` | unset | wandb logging, off when no key is set |
| `EXIT_INTERVAL`, `SAVE` | unset, 1 | for a short test, e.g. `EXIT_INTERVAL=30 SAVE=0` |

`DRY_RUN=1 bash examples/split_pglu_l_1.5b/train_split_pglu_l_1.5b.sbatch` prints the Megatron arguments without
submitting. They differ from job 4109615 only in paths, `--num-workers` and the wandb arguments.

The first job builds the dataset index cache for the 716 shards in `$OUT_DIR/cache/dataset`, which can take a while
before iteration 1 (the distributed timeout is 180 minutes for that reason).

## What the run is

- Model. 10 layers (1 dense, 9 latent MoE with 256 experts, top-8, one shared expert, latent size 384), hidden size
  768, 6 attention heads with 3 KV groups, sliding-window attention of 512 tokens with full attention and no RoPE in
  layers 6 and 10, attention output gate, sandwich norm, sequence length 8,192.
- Gate. Split PGLU-L in every MLP (dense and expert) in place of SwiGLU.
- Precision. bf16, with emulated MXFP4 (ALTO scale rule and recipe) on the MLP weight matrices fc1 and fc2 only.
  Attention and the latent projections stay bf16.
- Norm gain. The gain of the RMSNorm before the MLP is frozen at 1 (`NORM_FREEZE`, "gamma1premlp").
- Optimizer. MuonMD (`--optimizer md_decoupling`), lr 1e-3 for gains and embeddings, 1e-2 for matrices, linear
  decay to 1e-4, no warm-up, seed 42.

## Reference values from job 4109615

Loss (`lm loss`) of job 4109615, as a mean over the 100 iterations around each point. The data order is fixed by the
seed, so a run from this branch should follow these values closely (iterations 1–3 are 12.694, 12.396, 11.408).

| iteration | 100 | 1,000 | 2,500 | 5,000 | 10,000 | 15,000 | 17,000 |
|---|---|---|---|---|---|---|---|
| loss | 5.189 (single step) | 3.240 | 2.979 | 2.837 | 2.707 | 2.625 | 2.596 |

## Known issues on Alps

- Slow steps from data reads. With 1 data-loader worker per GPU (as in 4109615), 10–30 % of steps took 2–5 s instead
  of 0.7 s, because the worker could not always read the next samples from /capstor in time and every rank waits
  for the slowest one. 4 or 8 workers brought the median step back to 0.68–0.69 s in 2-node tests, and 8 workers
  left the fewest steps over 2 s (2.3 %). The number of workers does not change which samples a step sees.
- Rare crash after a file-system stall. 4109615 crashed at iteration 17,393 when /capstor stalled for 9 minutes
  and a data-loader worker then died with a bus error (a failed read of a memory-mapped shard). The job resubmits
  itself from the last checkpoint in that case. Checkpoints are saved every 3,600 iterations and at the end of each
  job.
