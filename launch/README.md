# How the AMD MI350X / MI355X MXFP4 runs are launched

This branch holds the Megatron code that the native MXFP4 training runs on the AMD cluster use. Three other pieces
are needed to reproduce a run, and they live elsewhere.

## ALTO kernels

The MXFP4 kernels come from an ALTO checkout that the launch script passes as `ALTO_DIR`. The matching code is the
branch `amd-mxfp4-native-2026-12-23` of github.com/yusif-askari/ALTO, which has the same name as this branch.

## Launch scripts

The launch scripts are on the branch `amd-mxfp4-native-2026-12-23` of github.com/yusif-askari/optional-project, in
the folder `amd-mi355x-mxfp4/train/`. The main script is `train_ladder.sbatch`. `run_chain.sbatch` runs several short
variants on one node, and `submit_full_run.sh` submits the full training runs as chained 12-hour jobs. The switches
and their defaults are documented at the top of `train_ladder.sbatch` and in `megatron/core/mxfp4_alto.py`.

## Model arguments

`train_ladder.sbatch` takes the model and training arguments from the swiss-ai/pretrain launch framework, through
`_research/launch/framework/lib/dump-args.sh` and the size file
`launch/framework/sizes/scaling-ladder/1.5b-moe-256e-latent-swa15-nope.sh` (for 3B
`3b-moe-256e-latent-swa15-nope.sh`). On the cluster,
`_research` is a symbolic link to a pretrain checkout at commit b463bd4 of the branch `chonk`. The submodule pointer
of `_research` in this repository was left unchanged.

That checkout has one local change, in `pretrain-common-sh.patch` next to this file. It lets the caller set
`REPO_DIR`, so the framework finds this Megatron checkout instead of its default path on the CSCS cluster. Apply it
with `git apply` inside the pretrain checkout.

## Not included

Credentials (the W&B key and entity are read from a `.env` file outside every repository), training data,
checkpoints, logs and benchmark results are not part of any of the three branches.
