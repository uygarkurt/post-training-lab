# Post-Training Lab

A minimal, hackable implementation of the full LLM post-training pipeline:
supervised fine-tuning (SFT), reinforcement learning with GRPO or Dr. GRPO,
on-policy distillation (OPD), evaluation, and inference. Each stage is a self-contained
script you can read top to bottom, understand completely, and bend to your own
dataset or reward.

The priority is clarity over abstraction: no framework to learn, no backend
layer hiding the algorithm, and no need to trace a dozen files to understand a
loss or training step. Implementations use native MLX on Apple Silicon and
PyTorch with CUDA on NVIDIA GPUs.

The implementations are designed to make post-training practical on consumer
hardware rather than requiring datacenter GPUs. The experiments in this
repository are run on an NVIDIA GeForce RTX 5060 Ti with 16 GB of VRAM and an
Apple M4 chip.

## Choose a backend

| Backend | Hardware | Status | Documentation |
| ------- | -------- | ------ | ------------- |
| MLX | Apple Silicon | Supported | [MLX backend](mlx_backend/README.md) |
| PyTorch (CUDA) | NVIDIA GPU | Supported | [PyTorch (CUDA) backend](cuda_backend/README.md) |

> **Note:** All scripts in `mlx_backend/` are AI-generated.

## Supported algorithms

| Algorithm | MLX (Apple Silicon) | PyTorch (CUDA) |
| --------- | ------------------- | -------------- |
| SFT | ✅ | ✅ |
| GRPO | ✅ | ✅ |
| Dr. GRPO | ✅ | ✅ |
| OPD | ✅ | ✅ |

## Supported tasks

Support below includes SFT, GRPO, Dr. GRPO, OPD, and evaluation.

| Task | Dataset | MLX (Apple Silicon) | PyTorch (CUDA) |
| ---- | ------- | ------------------- | -------------- |
| Math reasoning (GSM8K) | `gsm8k` | ✅ | ✅ |
| Tool calling (xLAM) | `xlam-tool-calling-mixed` | ✅ | ✅ |

Select a task in MLX or CUDA SFT, GRPO, Dr. GRPO, and OPD with `--dataset gsm8k`
(default) or `--dataset xlam-tool-calling-mixed`.

For example, train tool calling with MLX:

```bash
uv run --extra mlx -m mlx_backend.sft_train \
  --dataset xlam-tool-calling-mixed --checkpoint-dir ./checkpoints/mlx/sft
uv run --extra mlx -m mlx_backend.grpo_train \
  --dataset xlam-tool-calling-mixed --checkpoint-dir ./checkpoints/mlx/grpo
uv run --extra mlx -m mlx_backend.dr_grpo_train \
  --dataset xlam-tool-calling-mixed
```

## Tutorials

Each tutorial is a self-contained implementation that can be read and changed
without navigating through the rest of the repository. See the
[tutorial instructions](tutorials/README.md) for the general run command.

| Tutorial | Backend | Code | Presentation | Video |
| -------- | ------- | ---- | ------------ | ----- |
| 👉 Minimal GRPO | PyTorch (CUDA) | [`grpo_minimal_pytorch.py`](tutorials/grpo_minimal_pytorch.py) | [View slides](tutorials/presentations/GRPO.pdf) | [Watch on YouTube](https://www.youtube.com/watch?v=vVJjUglOURs) |
| 👉 Minimal OPD | PyTorch (CUDA) | [`opd_minimal_pytorch.py`](tutorials/opd_minimal_pytorch.py) | [View slides](tutorials/presentations/OPD.pdf) | [Watch on YouTube](https://youtu.be/3OvLKp5SmiE) |

## Shared requirements

- Python >= 3.12
- [uv](https://github.com/astral-sh/uv)

This repository uses one project environment. Install and run only the optional
backend dependencies you need. Use `--extra mlx` for MLX commands and
`--extra cuda` for CUDA commands.

## Project layout

```text
post-training-lab/
├── mlx_backend/             # Runnable Apple Silicon implementation
│   ├── sft_train.py
│   ├── grpo_train.py
│   ├── dr_grpo_train.py
│   ├── opd_train.py
│   ├── generate_text.py
│   ├── gsm8k_eval.py
│   └── xlam_function_calling_eval.py
├── cuda_backend/            # Runnable PyTorch implementation
│   ├── sft_train.py         # Supervised fine-tuning with LoRA or full training
│   ├── grpo_train.py
│   ├── dr_grpo_train.py
│   ├── opd_train.py
│   ├── generate_text.py
│   ├── gsm8k_eval.py
│   └── xlam_function_calling_eval.py
├── data_preparation/
│   ├── gsm8k.py             # Shared samples, DataLoaders, and answer matching
│   ├── xlam_function_calling.py
│   └── sft.py               # SFT padding and batching shared by all datasets
├── tutorials/
│   ├── README.md
│   ├── presentations/      # Tutorial slides (PDF)
│   ├── grpo_minimal_pytorch.py # Self-contained minimal PyTorch GRPO
│   └── opd_minimal_pytorch.py  # Self-contained minimal PyTorch OPD
└── checkpoints/             # Checkpoints and run logs (gitignored)
```

Both backends keep `run_logs/` (arguments, terminal output, and TensorBoard
events) beside step checkpoints under
`<checkpoint-dir>/<algorithm>_<timestamp>/`. CUDA trainers default to
`checkpoints/cuda/<algorithm>/`. MLX Dr. GRPO defaults to
`checkpoints/mlx/dr_grpo/`; the other MLX trainers retain CUDA output-path
defaults, so pass `--checkpoint-dir ./checkpoints/mlx/<algorithm>` to keep their
outputs separate.


Generate text or evaluate a PyTorch/CUDA checkpoint on the GSM8K test split:

```bash
uv run --extra cuda -m cuda_backend.generate_text --model_path <checkpoint>
uv run --extra cuda -m cuda_backend.gsm8k_eval --model_path <checkpoint>
```

Add `--load-adapter` when `<checkpoint>` is a PEFT adapter checkpoint. See the
[CUDA backend documentation](cuda_backend/README.md) for complete examples.

## Improvements

- [ ] Save memory and computation when `--kl-coef 0` in GRPO and Dr. GRPO on
  both backends. Currently, the frozen reference model is still loaded and its
  log-probabilities are computed even when the KL penalty is disabled. Skip the
  reference model and KL computation in that case, and adjust `train/kl`
  logging. Keep the old-policy log-probabilities needed for the PPO ratio.

## Citation
```bibtex
@misc{kurt2026post,
  title     = {Post-Training on the Clock: Specializing a Small Language Model on a Consumer GPU},
  author    = {Kurt, Uygar},
  year      = {2026},
  publisher = {Research Square},
  doi       = {10.21203/rs.3.rs-11540864/v1},
  url       = {https://doi.org/10.21203/rs.3.rs-11540864/v1}
}
```

## License

[MIT](LICENSE)
