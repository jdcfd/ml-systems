# ML systems plan workspace

Environment: uv project, Python 3.12, torch 2.11.0+cu128, all installed in `./.venv` (nothing global).

Activate:  `source ~/learning/ml-systems/.venv/bin/activate`
Or run without activating:  `uv run python script.py` (from this folder or below)
Add a package:  `uv add <pkg>`   Remove env:  `rm -rf .venv` (rebuild with `uv sync`)

## repos/
- nanoGPT              Karpathy's companion repo for "Let's build GPT" (week 1). Shakespeare char data already prepared.
- ng-video-lecture     Exact code written in the "Let's build GPT" lecture (week 1 reference).
- build-nanogpt        Step-by-step GPT-2 124M reproduction (week 2).
- spring2025-lectures  Stanford CS336 lecture code and slides (lecture 2 in week 1).

## Smoke test (Dec 13, 2026, RTX 3080 Laptop 8GB)
nanoGPT train_shakespeare_char, compile=False: ~55-60 ms/iter, val loss 2.52 after 50 iters.
Note: nanoGPT's MFU assumes A100 bf16 peak (312 TFLOPS), so its "6%" is relative to an A100.

## Layout
- **PLAN.md**: the full 13-week plan (weeks, resources, portfolio projects, skills checklist).
- **AGENTS.md**: notes for coding agents working in this repo.
- **week01/, week02/, ...**: my own exercises, plots and write-ups, one folder per week.
- **repos/**: read-only reference clones of third-party repos (not tracked by git).
