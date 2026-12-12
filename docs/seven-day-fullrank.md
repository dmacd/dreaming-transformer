# Pausing and resuming the seven-day full-weight study

The cluster runs one seed of Codestral 22B on L40S cards 0–3 and one seed of OLMo 2 7B on cards 4–7. Each job trains the common German lesson, runs the six dreaming lessons, then reloads the common checkpoint and runs the six text-only lessons. The common checkpoint includes the Adam moments and update count. The two methods have the same real minibatches. [Seven-day curriculum](short-dreaming-benchmark.md)

## Cluster controls

These commands work from a machine with SSH access to `snet-cluster`.

```bash
ssh snet-cluster '/data/dreaming-fullrank-seven/control status'
ssh snet-cluster '/data/dreaming-fullrank-seven/control pause'
ssh snet-cluster '/data/dreaming-fullrank-seven/control resume'
```

By default each command addresses **both** models. Append `22b` or `7b` to control one. Status reports the container, most recent phase and progress, cold-restart verification, published checkpoints and occupied GPU-hours. Each running hour counts as four GPU-hours per model. The accounting includes startup and checkpointing and excludes stopped intervals. `pause` sets persistent flags on both jobs first and waits for the workers to exit. An optimizer update already in flight finishes. During sampling or evaluation, the workers finish the current phase. Saving the full 22B state can take several minutes. After the command returns with both containers exited successfully, all eight GPUs are available. The flags persist until an explicit resume.

Each rank writes its full-precision master weights and both Adam moments on the cluster data volume. A checkpoint becomes eligible for resume after all four shards and their cursor have reached disk. The common fork stays available throughout both branches. During training, `pause` checkpoints the latest finished update. A normal run checkpoints after each 114 updates and each day. An abrupt host or container stop can repeat work since the last published checkpoint. Frozen bedtime samples and their teacher targets are saved before updates, so a continuation within a day uses the original teacher. Keep the job directories and model caches on the cluster when freeing GPUs.

The first launch deliberately exits each worker group after two real full-weight updates, loads all four shards into fresh processes and takes the third update. The small `jobs/{scale}/restart-verified.json` receipt contains the checkpoint name, hashes sampled from every parameter and Adam state on each rank, and the next loss and gradient norm. Job files live under `/data/dreaming-fullrank-seven`. Nightly metrics are in `jobs/{scale}/{shared,dream,text}/day-*.json`. Docker logs use `dream-seven-22b` and `dream-seven-7b`.

In the live test, pause request through container relaunch took **43 seconds at 7B** and **2 minutes 23 seconds at 22B**. The next full-weight update finished at 7B with loss 2.2822 and at 22B with loss 1.7754. Both matched their saved state fingerprints on all four ranks. The timing starts at an optimizer boundary when the checkpoint writer was ready. A pause requested during dream generation also waits for the phase to finish.

The first 7B post-fork sampler exceeded GPU memory. The worker recovered from all 114 shared updates and moved its idle optimizer moments to the host. A second operator test paused the recovered dreaming branch after update 3 of short day 2. It resumed from the same 2,048 dreams, top-32 teacher targets and 64 held-out dreams, and reached update 10. The target file hash and all four held-reference files matched across the stop. GPU accounting includes both the verification work and the failed worker's allocation. [Launch and recovery evidence](seven-day-fullrank-launch.json)

## Comparing the measurements

The common input contains 4,256 training passages and 1,024 held-out passages, with a verified Unicode text digest of `156c1a6a985322ca2a6d9abc789168b760b01218b476bab6bbf3848c1c09fc33`. OLMo receives the original 257-token windows. Codestral takes 240–440 tokens per passage. Both readers preserve every character. The archive retains the per-passage loss and predicted-token count, plus the loss over an identical UTF-8 suffix and its byte count. Use bits per shared byte for cross-model comparisons. Use within-model dreaming minus text-only contrasts for acquisition, forward transfer and forgetting. The public base models differ in pretraining and tokenizer, and the 22B study transfers the 7B full-weight learning rate of 0.000003. [Input preparation](../src/dreaming_transformer/seven_data.py)

Both learners use FP32 master weights, FP32 Adam, BF16 training, global gradient norm clipping at 1, and 16 real passages per update. Codestral shards its optimizer and master weights across host memory. OLMo updates on GPU and temporarily moves its idle Adam moments to host memory for sampling and evaluation. Both use a frozen FP16 cached sampler and BF16 bedtime predictions for targets. Full-state checkpoint I/O, sampling and evaluation contribute to elapsed time. Historical eight-card timings use a different device layout. [Training and evaluation](../src/dreaming_transformer/seven_run.py)

The cluster controller pins the production container by digest. Codestral additionally uses SentencePiece 0.2.1 and protobuf 5.29.5, available with the `seven` Python package extra. Each checkpoint records the model revision and native input hash. The job manifest records the worker release. [Runtime and device assignments](../scripts/seven-control)
