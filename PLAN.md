# 3-Month Plan: From HPC Communication Engineer to ML Systems

A 13-week, 8-10 hours/week plan (Dec 14, 2026 to Mar 14, 2027) that builds applied ML fluency, then goes deep on distributed training, MoE all-to-all and load balancing, and inference serving, with three portfolio projects built on your communication and load-balance strengths.

Live version: https://cursor.com/canvas/store-263e0e00-3dcc-4b87-9fb5-6917c19c715d/f5d45ffb-5a10-400c-8995-315b8462254f

## Contents

- Your skills map to ML systems
- How to run this plan
- Roadmap at a glance
- Phase 1: Applied ML foundations
- Phase 2: PyTorch distributed
- Phase 3: Model parallelism
- Phase 4: MoE and load balancing
- Phase 5: Inference systems
- Week 13: Kernels and interview readiness
- Portfolio projects
- Skills checklist
- Target roles and resume positioning
- Optional track: AI for science

> **The bet.** You already solve the core ML-systems problem every day: moving data between GPUs efficiently and keeping work balanced. The gap is applied ML fluency (training loops, model parallelism vocabulary, inference engines), not systems skill. So the plan spends 3 weeks on ML basics and the remaining 10 on systems topics where your experience gives you an edge.

## Your skills map to ML systems

| What you do now | ML systems equivalent | Proof to build |
|---|---|---|
| Domain decomposition and halo exchange | Data, tensor, pipeline, context and expert parallelism; sharding layouts | Comm-volume model that predicts measured traffic |
| Load balance across ranks | MoE expert imbalance, stragglers, request routing in serving | Imbalance study and a better placement or replication policy |
| MPI and GPU-aware comms | NCCL collectives, NVSHMEM, device-initiated comm (LSA, GIN) | NCCL vs DeepEP vs custom all-to-all benchmark |
| Hiding communication behind compute | FSDP prefetch, DDP bucketing, DualPipe-style overlap | Nsight trace showing exposed vs hidden comm |
| CUDA/HIP profiling and tuning | Nsight Systems, PyTorch profiler, Triton kernels, MFU analysis | Profiled, optimized training step with MFU numbers |

Gaps to close: training loop and optimizer fluency, mixed precision, Transformer FLOP and memory accounting, KV cache and batching in serving, and the framework APIs (torch.distributed, FSDP2, DTensor, Megatron-Core, vLLM).

## How to run this plan

- **Weekly budget:** 8-10 hours: about 4 reading and watching, about 5 hands-on. Hands-on output is what interviewers see, so protect it.
- **Holiday weeks:** Weeks 2 and 3 land on Dec 21 and Dec 28. Both are written to flex down to 5-6 hours; week 13 is a buffer for slippage.
- **Hardware:** Weeks 1-3 need one modern GPU. Weeks 4-12 need 2 GPUs at minimum and ideally 8 on one node (NVLink) for the MoE and parallelism work. Ask whether your employer has a test cluster you may use for learning; otherwise rent cloud GPUs by the hour for a few focused weekends. The CS336 page lists RunPod, Lambda, Paperspace and Together as examples; check current pricing.
- **Rule of thumb:** Every week ends with something committed to a public GitHub repo (script, plot or short write-up). By week 13 that repo is your portfolio.
- **Version caution:** This space moves fast (DeepEP, vLLM and torchtitan all changed recently). Pin versions in every benchmark README.
- **Link check:** All links below were opened on Dec 12, 2026 and returned HTTP 200.

## Roadmap at a glance

| Weeks | Dates | Phase | Main output |
|---|---|---|---|
| 1-3 | Dec 14 - Jan 3 | Applied ML foundations | GPT-2 124M reproduction with MFU numbers |
| 4-6 | Jan 4 - Jan 24 | PyTorch distributed | Collectives benchmark, DDP vs FSDP2 study, overlap trace |
| 7-8 | Jan 25 - Feb 7 | Model parallelism | TP/PP/CP comm-volume model and torchtitan sweep |
| 9-10 | Feb 8 - Feb 21 | MoE and load balancing | Toy EP MoE plus DeepEP/EPLB hands-on |
| 11-12 | Feb 22 - Mar 7 | Inference systems | vLLM benchmark and a disaggregated-serving design memo |
| 13 | Mar 8 - Mar 14 | Kernels and interviews | Polished repos, resume, mock interviews |

## Phase 1: Applied ML foundations (weeks 1-3)

*Goal: be able to train a small GPT and say exactly where its time and memory go.*

- **Week 1 · Dec 14: Train a tiny GPT from scratch.** Follow Karpathy's Zero to Hero through the 'Let's build GPT' lecture (nanoGPT is the companion repo). Write your own training loop with AdamW, LR schedule and gradient clipping. Read CS336 lecture 2 (PyTorch and resource accounting). Deliverable: loss curve plus a table of parameters, FLOPs per token and memory for your model.
- **Week 2 · Dec 21: Reproduce GPT-2 124M and measure MFU.** Watch 'Let's reproduce GPT-2 (124M)' and use build-nanogpt as reference. Add bf16 autocast, torch.compile and fused attention one at a time; log tokens/s and MFU after each. Light week: aim for 5-6 hours. Deliverable: optimization ladder table (change, tokens/s, MFU).
- **Week 3 · Dec 28: GPUs and kernels from the ML side.** CS336 lectures 5 (GPUs) and 6 (kernels, Triton). Profile one training step with the PyTorch profiler and label the top 10 kernels. Write a roofline-style note for matmul vs softmax vs layernorm. Run the Triton fused-softmax tutorial. Deliverable: annotated trace and Triton-vs-PyTorch softmax benchmark.

### Resources

- [Stanford CS336: Language Modeling from Scratch (2025 archive)](https://stanford-cs336.github.io/spring2025/) (Course, stanford-cs336.github.io)
- [CS336 Spring 2025 lecture videos](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) (Video, youtube.com)
- [CS336 lecture code and slides](https://github.com/stanford-cs336/spring2025-lectures) (Repo, github.com)
- [Karpathy: Neural Networks, Zero to Hero](https://karpathy.ai/zero-to-hero.html) (Course, karpathy.ai)
- [Karpathy: Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (Video, youtube.com)
- [nanoGPT](https://github.com/karpathy/nanoGPT) (Repo, github.com)
- [build-nanogpt](https://github.com/karpathy/build-nanogpt) (Repo, github.com)
- [PyTorch Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) (Docs, docs.pytorch.org)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) (Docs, triton-lang.org)

## Phase 2: PyTorch distributed (weeks 4-6)

*Goal: translate your MPI and NCCL instincts into torch.distributed, DDP and FSDP2, and measure overlap.*

- **Week 4 · Jan 4: torch.distributed and DDP.** Launch with torchrun and the NCCL backend. Write micro-benchmarks for all_reduce, all_gather, reduce_scatter and all_to_all across message sizes, and compare bus bandwidth with nccl-tests. Run your GPT under DDP on 2+ GPUs. Read the PyTorch Distributed paper (gradient bucketing and overlap). Deliverable: bandwidth-vs-size plot and a DDP scaling table.
- **Week 5 · Jan 11: ZeRO and FSDP2.** Read the ZeRO paper (stages 1-3) and the PyTorch FSDP paper. Work through the FSDP2 tutorial and convert your GPT to fully_shard. Compare peak memory and throughput against DDP. Read the data-parallel and ZeRO parts of the Ultra-Scale Playbook. Deliverable: DDP vs FSDP2 table plus a one-page alpha-beta communication-volume derivation.
- **Week 6 · Jan 18: Profile comm/compute overlap.** Capture an Nsight Systems trace of an FSDP2 step. Locate NCCL kernels on their streams, quantify exposed (non-overlapped) communication, and test layer-wrapping granularity and prefetch settings from the fully_shard docs. Deliverable: annotated trace and an 'exposed comm %' table. This seeds Project 3.

### Resources

- [The Ultra-Scale Playbook (Hugging Face)](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Guide, huggingface.co)
- [torch.distributed docs](https://docs.pytorch.org/docs/stable/distributed.html) (Docs, docs.pytorch.org)
- [Getting started with DDP](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) (Tutorial, pytorch.org)
- [Getting started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) (Tutorial, docs.pytorch.org)
- [fully_shard API reference](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) (Docs, docs.pytorch.org)
- [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704) (Paper, arxiv.org)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (Paper, arxiv.org)
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) (Paper, arxiv.org)
- [NCCL Tests](https://github.com/NVIDIA/nccl-tests) (Repo, github.com)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) (Docs, docs.nvidia.com)
- [GPU MODE lectures (see 16 on profiling and 17 on NCCL)](https://github.com/gpu-mode/lectures) (Lectures, github.com)
- [stas00 ML Engineering Open Book](https://github.com/stas00/ml-engineering) (Book, github.com)

## Phase 3: Model parallelism (weeks 7-8)

*Goal: explain and cost out tensor, pipeline, sequence/context and N-D parallelism like a halo-exchange problem.*

- **Week 7 · Jan 25: Tensor and pipeline parallelism.** Read Megatron-LM (tensor parallel), Reducing Activation Recomputation (sequence parallel), GPipe and the PTD-P paper (pipeline schedules). Apply the PyTorch tensor-parallel API (DTensor) to your GPT at TP=2 and TP=4. Deliverable: predicted vs measured communication volume per layer.
- **Week 8 · Feb 1: Context parallelism and composing parallelism.** Read Ring Attention and DeepSpeed Ulysses, then the 5D-parallelism material in the Ultra-Scale Playbook. Run torchtitan with FSDP2 plus TP on a small Llama-style model (add PP or CP if you have the GPUs). Skim Megatron-Core. Deliverable: parallelism-config sweep table and a short memo on how you would choose a config for N GPUs.

### Resources

- [Megatron-LM: Training Multi-Billion Parameter Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) (Paper, arxiv.org)
- [Efficient Large-Scale Language Model Training on GPU Clusters (PTD-P)](https://arxiv.org/abs/2104.04473) (Paper, arxiv.org)
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (Paper, arxiv.org)
- [GPipe: Efficient Training of Giant Neural Networks](https://arxiv.org/abs/1811.06965) (Paper, arxiv.org)
- [Ring Attention with Blockwise Transformers](https://arxiv.org/abs/2310.01889) (Paper, arxiv.org)
- [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) (Paper, arxiv.org)
- [Tensor parallel and DTensor docs](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html) (Docs, docs.pytorch.org)
- [Pipeline parallelism docs](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) (Docs, docs.pytorch.org)
- [torchtitan (FSDP2, TP, PP, CP, EP)](https://github.com/pytorch/torchtitan) (Repo, github.com)
- [TorchTitan paper](https://arxiv.org/abs/2410.06511) (Paper, arxiv.org)
- [Megatron-LM and Megatron-Core](https://github.com/NVIDIA/Megatron-LM) (Repo, github.com)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed) (Repo, github.com)
- [How To Scale Your Model (JAX scaling book)](https://jax-ml.github.io/scaling-book/) (Book, jax-ml.github.io)
- [picotron: minimal 4D-parallel training](https://github.com/huggingface/picotron) (Repo, github.com)

## Phase 4: MoE and load balancing (weeks 9-10)

*Goal: be the person who can explain why expert-parallel all-to-all is slow and what to do about it.*

- **Week 9 · Feb 8: MoE foundations and routing imbalance.** Read Switch Transformer (capacity factor, auxiliary loss), GShard, DeepSeekMoE and the DeepSeek-V3 report (its MoE load balancing and expert-parallel deployment). Build a toy MoE layer in PyTorch with a top-k router and expert parallelism via all_to_all_single. Log tokens per expert and per rank and the resulting step-time straggler effect under skewed routing. Deliverable: toy MoE repo with imbalance histograms. This starts Projects 1 and 2.
- **Week 10 · Feb 15: DeepEP, EPLB and EP serving.** Read the DeepEP README and run its tests on a multi-GPU node. Note that DeepEP V2 has an NCCL Gin backend, which is directly your NCCL device API knowledge, and that its README says V1's NVSHMEM backend was removed in V2.5. Read the EPLB algorithm (redundant experts, hierarchical placement) and its 'Expert load balancing' section in the DeepEP README. Skim the Megatron-Core MoE README and the vLLM expert-parallel page. Watch GPU MODE lectures 17 and 67 (NCCL; NCCL and NVSHMEM). Deliverable: Project 1 harness running your all_to_all and DeepEP dispatch/combine side by side.

### Resources

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (Paper, arxiv.org)
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (Paper, arxiv.org)
- [Switch Transformers](https://arxiv.org/abs/2101.03961) (Paper, arxiv.org)
- [GShard](https://arxiv.org/abs/2006.16668) (Paper, arxiv.org)
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (Paper, arxiv.org)
- [Tutel: Adaptive Mixture-of-Experts at Scale](https://arxiv.org/abs/2206.03382) (Paper, arxiv.org)
- [DeepEP: expert-parallel communication library](https://github.com/deepseek-ai/DeepEP) (Repo, github.com)
- [EPLB: Expert Parallelism Load Balancer](https://github.com/deepseek-ai/eplb) (Repo, github.com)
- [MoonEP (dynamic redundant experts)](https://github.com/MoonshotAI/MoonEP) (Repo, github.com)
- [UltraEP](https://github.com/Dots-Infra/UltraEP) (Repo, github.com)
- [Tutel](https://github.com/microsoft/tutel) (Repo, github.com)
- [Megatron-Core MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md) (Docs, github.com)
- [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) (Docs, docs.vllm.ai)
- [NCCL Device-Initiated Communication (LSA, GIN)](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html) (Docs, docs.nvidia.com)
- [NVSHMEM documentation](https://docs.nvidia.com/nvshmem/) (Docs, docs.nvidia.com)
- [DeepSeek open-infra-index](https://github.com/deepseek-ai/open-infra-index) (Repo, github.com)

## Phase 5: Inference systems (weeks 11-12)

*Goal: reason about KV cache, batching and prefill/decode trade-offs, then apply EP and load balancing to serving.*

- **Week 11 · Feb 22: PagedAttention, vLLM and batching.** Read the PagedAttention paper and Sarathi-Serve (chunked prefill). Run vLLM with an open model and benchmark throughput and latency under rising load. Write a KV-cache sizing calculator (layers, KV heads, head dim, dtype, sequence length). Read about GQA for why KV heads matter. Deliverable: calculator plus a latency-vs-throughput curve.
- **Week 12 · Mar 1: Disaggregated prefill/decode and SGLang.** Read DistServe, Splitwise and Mooncake. Read the vLLM disaggregated prefilling page (marked experimental) and the SGLang docs; watch GPU MODE lecture 35 (SGLang performance optimization). Deliverable: a 2-page design memo, 'serving an MoE model on N GPUs', covering parallelism choice, KV transfer, and request and expert load balancing.

### Resources

- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Paper, arxiv.org)
- [Sarathi-Serve: Taming Throughput-Latency Tradeoff](https://arxiv.org/abs/2403.02310) (Paper, arxiv.org)
- [DistServe: Disaggregating Prefill and Decoding](https://arxiv.org/abs/2401.09670) (Paper, arxiv.org)
- [Splitwise: phase splitting for generative LLM inference](https://arxiv.org/abs/2311.18677) (Paper, arxiv.org)
- [Mooncake: KVCache-centric disaggregated architecture](https://arxiv.org/abs/2407.00079) (Paper, arxiv.org)
- [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671) (Paper, arxiv.org)
- [SGLang paper](https://arxiv.org/abs/2312.07104) (Paper, arxiv.org)
- [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (Paper, arxiv.org)
- [GQA: Grouped-Query Attention](https://arxiv.org/abs/2305.13245) (Paper, arxiv.org)
- [vLLM documentation](https://docs.vllm.ai/en/latest/) (Docs, docs.vllm.ai)
- [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/) (Docs, docs.vllm.ai)
- [vLLM repository](https://github.com/vllm-project/vllm) (Repo, github.com)
- [SGLang repository](https://github.com/sgl-project/sglang) (Repo, github.com)
- [SGLang documentation](https://docs.sglang.io/) (Docs, docs.sglang.io)
- [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) (Repo, github.com)

## Week 13: Kernels and interview readiness

*Mar 8. Also the slippage buffer: if a phase ran long, spend this week finishing it.*

- **Kernels: FlashAttention concepts and Triton, as needed.** Read FlashAttention (IO-aware tiling) and skim FlashAttention-2 and 3. Watch GPU MODE lectures 12 (Flash Attention) and 14 (Triton). Do a few Triton Puzzles. You do not need to out-write FlashAttention; you need to explain tiling, online softmax and why it is memory-bound.
- **Portfolio: Polish repos and publish a write-up.** Each project repo gets a README with a headline result, hardware, versions, reproduction commands and plots. Publish one blog-style write-up for Project 1.
- **Interviews: Rehearse the standard questions.** Practice out loud: alpha-beta cost of ring vs tree all-reduce; memory per GPU under DDP, ZeRO-3 and TP; MFU calculation; why MoE all-to-all stalls on imbalance; KV cache size for a given model and batch; prefill vs decode bottlenecks; how you would debug a slow NCCL job. Do 2-3 mock interviews with peers.

### Resources

- [FlashAttention](https://arxiv.org/abs/2205.14135) (Paper, arxiv.org)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) (Paper, arxiv.org)
- [FlashAttention-3](https://arxiv.org/abs/2407.08608) (Paper, arxiv.org)
- [Triton Puzzles](https://github.com/gpu-mode/Triton-Puzzles) (Repo, github.com)
- [GPU MODE YouTube channel](https://www.youtube.com/@GPUMODE) (Video, youtube.com)
- [GPU MODE reference kernels](https://github.com/gpu-mode/reference-kernels) (Repo, github.com)
- [llm.c (GPT-2 training in C/CUDA)](https://github.com/karpathy/llm.c) (Repo, github.com)
- [CUTLASS](https://github.com/NVIDIA/cutlass) (Repo, github.com)
- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (Repo, github.com)

## Portfolio projects

*Do Project 1 for sure, plus one of Projects 2 or 3. Three is too much at 8-10 hours a week.*

### Project 1: Expert-parallel all-to-all under skewed routing

- **Scope:** Benchmark MoE dispatch/combine across (a) plain torch.distributed all_to_all, (b) DeepEP, and (c) a small custom kernel using NCCL device-initiated comm (LSA intra-node, GIN inter-node if you have two nodes). Sweep tokens, hidden size, top-k, expert count and routing skew (uniform to heavily skewed, ideally also traces from a real MoE model). Optionally add NVSHMEM: DeepEP's V1 NVSHMEM backend is removed in current releases, so pin an older release or write a small NVSHMEM kernel.
- **Deliverable:** Public repo with reproducible harness, plots of latency and achieved bandwidth vs skew and scale, an alpha-beta model that predicts the curves, and a blog-style write-up with recommendations.
- **Why it impresses:** It is the exact bottleneck of large MoE training and serving, it uses the APIs you already know (NCCL device API, NVSHMEM), and the model-vs-measurement discipline shows senior-level performance thinking.

### Project 2: Communication-aware expert placement and replication

- **Scope:** Collect routing traces from an open MoE (Mixtral is a documented option) and build a simulator of per-rank load and inter-node traffic. Compare static placement, DeepSeek's EPLB policies, and your own approaches from CFD load balancing: weighted graph partitioning of co-activated experts and diffusive or periodic rebalancing with migration cost. Optionally apply the same idea to request routing across inference replicas.
- **Deliverable:** Simulator repo, a table of imbalance (max/mean load) and traffic across policies, and a short write-up on when replication beats re-placement.
- **Why it impresses:** It shows you can turn domain-decomposition expertise into an ML-specific result with numbers, and it is cheap to run because it needs little GPU time.

### Project 3: Comm/compute overlap in FSDP2

- **Scope:** Take a 1-8B-class model in torchtitan on 2-8 GPUs. Quantify exposed communication with Nsight Systems, then test wrapping granularity, prefetch depth, and reduce-scatter and all-gather ordering. Compare against your analytical communication model across model sizes and GPU counts.
- **Deliverable:** Annotated traces, a before/after throughput and MFU table, and a bug report or PR with your findings to torchtitan or PyTorch.
- **Why it impresses:** Overlap is the daily work of training infra teams, and a trace-driven optimization story is the exact format of a strong interview answer.

### Open-source contribution targets

- [DeepEP issues (and its Expert load balancing section)](https://github.com/deepseek-ai/DeepEP/issues) (Issues, github.com)
- [torchtitan](https://github.com/pytorch/torchtitan) (Repo, github.com)
- [vLLM good first issues](https://github.com/vllm-project/vllm/labels/good%20first%20issue) (Issues, github.com)
- [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/) (Guide, docs.vllm.ai)
- [PyTorch issues labeled oncall: distributed](https://github.com/pytorch/pytorch/labels/oncall%3A%20distributed) (Issues, github.com)
- [NCCL Tests](https://github.com/NVIDIA/nccl-tests) (Repo, github.com)
- [PyTorch CONTRIBUTING guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md) (Guide, github.com)

Best first target: DeepEP (or MoonEP/UltraEP) around expert load balancing and its NCCL Gin backend, since that is where your NCCL device API and load-balance background applies most. Start with a reproducible benchmark, docs fix or small bug report, then move to a PR. I did not check which specific issues are open today; pick them when you start.

## Skills checklist

*Status as of Dec 12, 2026. Ticks for existing skills reflect what you told me; the rest are to do. Ask me to update it as you progress.*

### Already strong

- [x] MPI and GPU-aware communication, domain decomposition
- [x] CUDA/HIP programming and GPU profiling basics
- [x] NCCL device API concepts (LSA, GIN, windows) and NVSHMEM
- [x] Transformer architecture (conceptual)

### Applied ML

- [ ] Train a GPT with your own loop, bf16, gradient accumulation (Weeks 1-2)
- [ ] Compute FLOPs, memory and MFU for a Transformer by hand (Weeks 1-2)
- [ ] Read a PyTorch profiler trace and label the top kernels (Week 3)

### Distributed training

- [ ] Use torchrun and process groups; benchmark collectives against nccl-tests (Week 4)
- [ ] Explain DDP bucketing and overlap (Week 4)
- [ ] Explain ZeRO stages 1-3 and FSDP2 memory trade-offs (Week 5)
- [ ] Quantify exposed communication in an Nsight Systems trace (Week 6)
- [ ] Explain TP, sequence parallel, PP schedules and context parallelism, with comm volumes (Weeks 7-8)
- [ ] Pick and justify a parallelism config for a given model and GPU count (Week 8)

### MoE

- [ ] Explain top-k routing, capacity factor and auxiliary-loss vs other balancing (Week 9)
- [ ] Implement expert parallelism with all-to-all and measure imbalance impact (Week 9)
- [ ] Run DeepEP and explain dispatch/combine, hybrid vs direct modes and its Gin backend (Week 10)
- [ ] Explain EPLB redundant experts and hierarchical placement (Week 10)

### Inference

- [ ] Compute KV cache size and explain PagedAttention and continuous batching (Week 11)
- [ ] Explain chunked prefill and prefill/decode disaggregation trade-offs (Weeks 11-12)
- [ ] Benchmark vLLM or SGLang and interpret the latency-throughput curve (Weeks 11-12)

### Kernels and career

- [ ] Explain FlashAttention tiling and online softmax; write one Triton kernel (Weeks 3 and 13)
- [ ] One portfolio project fully published with write-up (By week 13)
- [ ] One merged or submitted open-source PR or substantive issue (By week 13)
- [ ] Resume updated and 2-3 mock interviews done (Week 13)

## Target roles and resume positioning

| Role title (varies by company) | Emphasis | Your fit |
|---|---|---|
| ML Systems / Training Infrastructure Engineer | Distributed training frameworks, parallelism, fault tolerance, cluster efficiency | Strong: comms, scaling, profiling |
| Inference / Serving Engineer | Batching, KV cache, scheduling, latency and throughput, request load balancing | Good: needs phase 5 depth |
| GPU Performance Engineer | Kernels, roofline analysis, profiling, tuning on Nsight tools | Strong: CUDA/HIP background |
| Communication Libraries / Collectives Engineer | NCCL-like libraries, topology, algorithms, network and GPU-initiated comm | Very strong: closest to your current work |
| HPC / AI-for-Science Engineer | Scaling simulation and physics-ML workloads | Very strong: CFD plus performance |

Titles overlap heavily, so read job descriptions rather than titles. Piffy is watching postings; compare what keeps recurring with this list.

### Positioning your CFD and lattice-Boltzmann experience

1. Translate vocabulary: domain decomposition becomes sharding and parallelism strategy; halo exchange becomes point-to-point and all-to-all; load imbalance becomes stragglers and expert or request imbalance.
2. Lead with outcomes you can state truthfully, such as scaling efficiency, percent of communication hidden, speedup, or GPU count. Use your real numbers and avoid anything covered by your employer's confidentiality.
3. Put a Projects section with links to the public repos above your CFD history, and name the stack: PyTorch, torch.distributed, NCCL, DeepEP, vLLM, Nsight.
4. State the career story in two lines in your summary: 'HPC communication and load-balance engineer moving into ML systems; built and benchmarked MoE expert-parallel communication.'
5. Keep the PhD/postdoc as credibility for numerical rigor: cost models, validation against measurements, reproducibility.

## Optional track: AI for science

*About 1-2 hours a week alongside the main plan, or after week 12. Keeps the door open without diluting the systems focus.*

1. **Learn the models.** Read Fourier Neural Operator, Adaptive Fourier Neural Operators and FourCastNet to see what physics-ML looks like in practice.
2. **Explore the framework.** Skim the NVIDIA PhysicsNeMo docs and repo examples, and check its docs for current distributed and domain-parallel support before planning a scaling project.
3. **Build a small LBM-flavored project.** Generate your own 2D flow data with a simple lattice-Boltzmann solver, train a small neural operator surrogate, and measure accuracy and speedup against the solver. Then scale training across GPUs with FSDP2 or DDP and report scaling efficiency.

- [NVIDIA PhysicsNeMo documentation](https://docs.nvidia.com/physicsnemo/latest/index.html) (Docs, docs.nvidia.com)
- [NVIDIA PhysicsNeMo repository](https://github.com/NVIDIA/physicsnemo) (Repo, github.com)
- [PhysicsNeMo examples](https://github.com/NVIDIA/physicsnemo/tree/main/examples) (Examples, github.com)
- [Fourier Neural Operator for Parametric PDEs](https://arxiv.org/abs/2010.08895) (Paper, arxiv.org)
- [Adaptive Fourier Neural Operators](https://arxiv.org/abs/2111.13587) (Paper, arxiv.org)
- [FourCastNet](https://arxiv.org/abs/2202.11214) (Paper, arxiv.org)
