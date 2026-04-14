```
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
```

## Project Overview
炼丹炉 (Novel Trainer) is a web-based tool for fine-tuning LLMs on novel text using Apple MLX + LoRA, optimized for Apple Silicon. It supports novel crawling, data slicing, LoRA/QLoRA training, and GGUF model export with a unified web UI.

## Common Commands
| Task | Command | Notes |
|------|---------|-------|
| Install base dependencies | `pip install -r requirements.txt` | |
| Install MLX training deps | `pip install "mlx-lm[train]"` | Requires Apple Silicon Mac (M1/M2/M3/M4). Installs mlx, mlx-lm, sentencepiece, etc. |
| Start development server | `python main.py` | Runs on http://127.0.0.1:8000, auto-creates required data directories on first run |

## Architecture
### Stack
- Backend: FastAPI + Uvicorn
- Training: MLX + mlx-lm (LoRA/QLoRA fine-tuning on Apple Silicon)
- Core functionality: Python (crawler, data processing, training, export)
- Frontend: Static HTML/JS served from `static/` directory

### Key Structure
```
├── main.py                  # FastAPI entry point (lifecycle, routes, CORS config)
├── core/                    # Core business logic
│   ├── crawler.py           # Novel crawling + background task manager
│   ├── slicer.py            # Text slicing for training dataset generation
│   ├── trainer.py           # MLX LoRA training implementation
│   └── exporter.py          # Model fuse + GGUF export (via mlx_lm.fuse)
├── routes/                  # API route definitions
│   ├── novels.py            # Novel file management API
│   ├── datasets.py          # Dataset generation API
│   ├── training.py          # Training job management API
│   ├── models.py            # Model export/management API
│   └── crawler.py           # Crawling task management API
├── static/                  # Frontend static files
└── data/                    # All user data (auto-created)
    ├── novels/              # Raw crawled/uploaded novel text
    ├── datasets/            # Processed training datasets
    ├── models/              # Trained models (adapter, merged, GGUF)
    └── runs/                # Training run logs and outputs
```

### Important Patterns
1. **Background Tasks**: All long-running operations (crawling, slicing, training, export) run via the `TaskManager` singleton in `core/crawler.py`
2. **Training Process**: Training runs in a `multiprocessing.Process` subprocess. MLX LoRA training uses `mlx_lm.tuner.trainer.train()` with `TrainingCallback` for progress reporting via `events.jsonl`
3. **Path Handling**: All paths use absolute paths based on `BASE_DIR` from main.py to avoid cwd drift
4. **API Prefix**: All API endpoints are under `/api/` prefix, static frontend served at root
5. **CORS**: Restricted to localhost only by default (no public exposure)
6. **Model Export**: Adapter fusing via `mlx_lm.fuse`, GGUF export (fp16), optional secondary quantization via `llama-quantize`
