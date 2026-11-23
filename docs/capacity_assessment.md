# Dreaming Transformer: initial plan and L40/L40S capacity review

Date: 2026-11-17. Source: `Dreaming_Transformers_8B_Specification.pdf`, version 1.0.

## Status and recommendation

Proceed with reference recovery, environment inventory and Phase 0 preparation.
Full-parameter training of the specified 7B model on eight 48 GB L40-class GPUs looks
feasible in principle. The user's "L40s" could mean multiple L40 GPUs or the L40S
product; their compute performance differs, so the exact name must be verified.
Keep the scientific protocol and first adapt memory
lifetimes and generation batch size. This is a calculation, not a demonstrated
fit or a measurement of the supplied server.

The local project initially contained only the specification. The SSH key exists
at `/home/daniel/.ssh/snet-cluster` with mode 0600. The first connection attempt
failed locally, before connecting or authenticating, with
`socket: Operation not permitted`. Consequently GPU count/model, free VRAM,
CPU/RAM, storage, topology and software on `ubuntu@202.181.159.241` remain
unverified. No remote software was changed and no training was launched.

The reference module `gpt2cap31.py` and notebook `pct_sleep_colab31.ipynb` were
not found in the local project tree or by Library title search. The companion
background PDF was located in the account. The module and notebook are required
to certify a faithful port: the specification explicitly makes reference code
authoritative for algorithm semantics and uses the notebook for data building.
The inventory also searches for named companions on the remote host.

## Proposed experiment

The learner receives new text each simulated day. A recent copy of that learner
writes unconditional text samples called dreams. Training alternates ordinary
next-token learning on today's text with distillation on dreams. For distillation,
the anchor specifies its top 32 token probabilities; the remaining probability
mass follows the learner's detached distribution. This is neither ordinary
training on the sampled dream tokens nor full-vocabulary teacher distillation.

Fixed morning/bedtime anchors can write dreams and precompute targets before
training begins. They then need no resident teacher. The always-on arm instead
maintains a full float32 exponential moving average (EMA), updated after every
optimizer step, and computes its targets live.

The primary model is `allenai/OLMo-2-1124-7B`, base, with an exact revision to be
pinned. The stream is 38 simulated days of Python, German, Dutch, biomedical
abstracts and French, including mixtures and returns to previous domains. Each
day has 640 windows of 257 tokens: 608 for training and 32 held out. No old raw
stream archive is available to the main arms; evaluation data stay held out.

| Stage | Work | Checkpoint for review |
| --- | --- | --- |
| Phase 0 | Tiny-model checks; GPT-2 124M/355M replication; small distributed parity check | G0 |
| Phase 1 | Timed 7B days; three-rate sweep; learning/novelty checks; revised runtime forecast | G1 |
| Experiment 1 | Five arms, two seeds, 38 days per run | G2 |
| Later experiments | Rolling recent-text revisits; replay and no-dream calibration; capabilities; approximately 180-day stream; variants | Selected after G2; stream reviewed at G3 |

| Core arm | Text learning | Retention mechanism |
| --- | --- | --- |
| Plain fine-tuning | Three shuffled night passes | None |
| Night dreaming | Three shuffled night passes | Bedtime anchor; interleaved dreams and final dream block |
| Day, bunched repeats | Each arrival learned now and two/four arrivals later | Morning anchor; final dream block |
| Day once, evening repeats | Once on arrival; two shuffled evening passes | Morning anchor; interleaved dreams and final dream block |
| Always-on EMA | Bunched daytime repeats | Live EMA targets; dream blocks distributed through the day |

Per dreaming day: 114 text steps, 114 interleaved dream steps and 160 block dream
steps, totaling 388 optimizer steps. Text and dream batches both have 16 sequences
globally. There are 2,048 training dreams of 129 tokens and 64 held dreams.
Each text step predicts 256 tokens per sequence; each dream step predicts 128.
Plain fine-tuning has only 114 optimizer steps. The full core comparison comprises
380 simulated arm-days, with evaluation at night 0 and after every day.

Measure acquisition, forgetting, general-English cross-entropy, distribution
drift, same-day usefulness, dream health, runtime and memory. The specification's
"learned" metric is mean domain cross-entropy at the ends of their first phases;
lower is better. "Lost" is final mean domain cross-entropy minus that value.

## Changes for eight L40 or L40S GPUs

NVIDIA specifies 48 GB, 864 GB/s device-memory bandwidth, PCIe Gen4 x16 and no
NVLink for both L40 and L40S. The memory and communication recommendations below
apply to both; compute throughput differs. The supplied host's actual GPU names
and topology must still be checked.

1. Preserve full training, Adam, float32 optimizer/master state, bfloat16 compute
   and float32 reductions. Do not substitute adapters, quantization or smaller
   optimizer batches to solve an engineering problem.
2. Start dream generation with 16-32 sequences per GPU, instead of the large
   H100-oriented batches. Preserve the total dream count and plain temperature-1
   sampling. Use independent seeded streams; changing batch layout can change
   sampled sequences, so freeze the implementation before comparing arms and
   recheck the specified equality conditions.
3. Release the full bfloat16 writer replica and generation cache before backward.
   Rebuild the replica only for writing events. Fixed-anchor designs need no
   teacher during training. Allocate/release in the same way for every arm where
   applicable, and measure allocator-reserved as well as allocated memory.
4. Keep the EMA float32 and sharded. Teach with a sharded forward in its arm;
   do not keep a second full float32 teacher per GPU. Budget the teacher's
   transient all-gathers as well as learner activations.
5. Use block-level activation checkpointing and full sharding initially. After
   freeing the writer, benchmark keeping gathered weights between forward and
   backward (`reshard_after_forward=False`), which trades extra VRAM for one
   fewer parameter gather. Select a consistent validated policy for an experiment.
6. Keep global batches at 16 (two sequences per GPU). Generation batching can
   change independently of optimizer batching. Keep token counts and step order.
7. Replace H100 timing assumptions with measurements of PCIe collectives,
   generation, live-EMA teaching, optimizer steps, evaluation and checkpoint I/O.

### Memory arithmetic

The following uses an 8.0-billion-parameter model as a conservative approximation;
GB means 1,000,000,000 bytes. OLMo's exact parameter count and actual free VRAM
will determine the final budget.

| Allocation | Total across the node | Per GPU with eight-way sharding |
| --- | --- | --- |
| Float32 master parameters | 32 GB | 4 GB |
| Float32 gradients | 32 GB | 4 GB |
| Two float32 Adam moments | 64 GB | 8 GB |
| Learner subtotal | 128 GB | 16 GB |
| Float32 EMA, when used | 32 GB | 4 GB |
| Full bfloat16 writer on every GPU | 128 GB | 16 GB |

For OLMo 2, the published configuration has 32 layers, 32 key/value heads and
head width 128. A bfloat16 key/value cache therefore costs 524,288 bytes per
sequence token. At 145 generation positions, batches of 16, 32 and 128 cost
approximately 1.22, 2.43 and 9.73 GB per GPU respectively.

With an 8B model, the retained learner state, EMA and full writer already consume
36 GB per GPU. A 32-sequence generation cache adds about 2.43 GB, before
communication buffers, temporary gathers, logits and allocator fragmentation.
This is plausible on 48 GB, but the original document's 40-50 GB peak estimate
is not comfortable headroom. During training, releasing the writer and cache
leaves approximately 16-20 GB of persistent sharded state, plus activations,
temporary gathered parameters, logits and communication buffers.

These are allocations by phase, not a sum of every temporary allocation at all
times. Gradients may also be released before generation. The actual peak must be
measured across at least an optimizer step, replica refresh, generation, live
teacher forward and checkpoint save, not only at initial model load.

### Communication and runtime

Full sharding repeatedly exchanges weights and gradients. With eight ranks,
each rank receives seven eighths of the model in a gather. At 8B parameters,
two bfloat16 parameter gathers plus a float32 gradient reduce-scatter correspond
to roughly 56 GB of ring traffic sent per rank per optimizer step (and a similar
amount received). This is an approximate algorithm-dependent traffic model, not
a benchmark. At 388 steps it is about 21.7 TB per dreaming day, excluding live
teacher traffic, replica refreshes and evaluation. Keeping parameters after
forward removes one of the two learner gathers.

PCIe Gen4 x16 provides approximately 32 GB/s in each direction at its theoretical
limit. This traffic estimate alone suggests many minutes per dreaming day even
before practical topology penalties. Compute/communication overlap changes the
observed breakdown; it does not establish that the H100's 1.5-2.5-minute days
transfer to this server. Collectives, peer access and CPU-socket crossings need
measurement. Do not equate the vendor's sparse tensor-core peak with dense
training throughput.

Sensitivity only, not a forecast: 380 arm-days at 5, 10 or 20 minutes each would
take approximately 31.7, 63.3 or 126.7 node-hours, respectively, before the pilot
and extra work. Use arm-specific timings in the real projection because the
no-dream arm is cheaper and the EMA arm performs additional teacher work.

### Storage and RAM

A resumable 8B checkpoint is approximately 96 GB for parameters plus Adam
moments, or 128 GB with EMA, without gradients. Keeping the previous valid
checkpoint until a replacement is complete can temporarily require 256 GB.
Fifteen bfloat16 evaluation snapshots plus a base snapshot add approximately
256 GB. Model caches, software, data, logs and filesystem headroom add more.
Plan for at least approximately 600 GB free fast storage for the full retained
output set, preferably 1 TB. Less can work if snapshots are exported after
validation. Check mount types and capacity; do not assume home storage is NVMe.

Loading/sharding must avoid constructing eight full float32 model copies in host
RAM. Use memory-efficient loading and sharded saves. Available RAM and cgroup
limits are unknown until the host is inspected; do not impose an unsupported
hard RAM minimum or offload optimizer states by default.

## Experimental issues to settle

- Recover the reference module/notebook first. The PDF has apparent indentation
  issues in pseudocode: `day_plan` appears to return inside its loop, and the
  dream loss/update appears inside the live-target branch. Treat them as issues
  to reconcile against the source, not executable reference code.
- T6 requests a day-4 checkpoint for its resume test, whereas production saving
  is every sixth day. Support an explicit checkpoint cadence for the test.
- The day-1 identical-pool requirement must be interpreted by writing event.
  In a live-EMA arm, later stretches can differ after learning; initial writers
  and streams must be compared where they actually share a state and plan.
- The pilot should retain the specified novelty test. An open pretraining corpus
  enables overlap checks but does not itself prove the stream is novel. Static
  older-domain adaptation and post-cutoff fact acquisition are separate claims.
- Equal text exposure does not mean equal compute: the dream arms have 388
  updates versus 114 in plain fine-tuning. Report this directly and prioritize
  the planned stored-replay and once-without-dreams calibrations after the core
  run. A further compute-matched control should be specified before claiming a
  dreaming-specific advantage per unit of compute.
- Two seeds and 38 days are a replication and scale test. They cannot establish
  indefinitely bounded forgetting; use the longer-stream follow-up for stronger
  claims, with uncertainty reported.
- The specification's 1.5x compute guard is based on H100 estimates. Record a
  hardware-specific baseline at the pilot review before using that guard to
  decide whether a long L40S run is over budget.

## Executable next step

From the project directory:

```bash
bash scripts/inspect_remote.sh > /tmp/dreaming-transformer-preflight.json
```

The wrapper uses the supplied key and host. It streams a standard-library Python
inventory over SSH, performs no installs or downloads and leaves no program on
the server. It reports GPU inventory/free memory/process occupancy/topology,
peer-access matrices, CPU/NUMA, RAM, mounted storage, current Python packages,
CUDA/PyTorch/distributed availability and bounded companion-file discovery.
It does not dump environment variables or read SSH keys on the remote host.

The SSH host must already be trusted in the invoking user's known-hosts file.
Unknown or changed host keys are refused, not silently accepted. If needed,
connect normally and verify the host fingerprint through the server provider.
The default probe uses the remote `python3`; it also identifies some common
alternative environments. Missing packages in that interpreter do not establish
that packages are absent from every environment on the server.

Once the inventory is available: select the existing environment or an isolated
one, obtain the two companion sources, implement/validate the single-GPU port,
check distributed parity, then measure a complete 7B day and update this review.
Do not launch the 380-day comparison from an unmeasured capacity estimate.

## Primary technical sources

- NVIDIA L40S specifications: https://www.nvidia.com/en-us/data-center/l40s/
- NVIDIA L40 specifications: https://images.nvidia.com/content/Solutions/data-center/vgpu-L40-datasheet.pdf
- OLMo 2 model: https://huggingface.co/allenai/OLMo-2-1124-7B
- OLMo 2 configuration: https://huggingface.co/allenai/OLMo-2-1124-7B/blob/main/config.json
- FSDP2 and its memory/communication tradeoff: https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html
- NVIDIA NCCL troubleshooting: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html

Documentation consulted on 2026-11-17. Match implementation APIs to the actual
installed PyTorch version before pinning a software stack.
