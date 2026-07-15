```
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
```

## Project Overview
炼丹炉 (Novel Trainer) is a web-based tool for fine-tuning LLMs on novel text using LoRA, with dual backend support for both Apple MLX and NVIDIA CUDA (PyTorch). It supports novel crawling, data slicing, LoRA/QLoRA training, and model export with a unified web UI.

## Common Commands
| Task | Command | Notes |
|------|---------|-------|
| Install base dependencies | `pip install -r requirements.txt` | |
| Install MLX training deps | `pip install "mlx-lm[train]"` | Apple Silicon Mac (M1/M2/M3/M4) |
| Install CUDA training deps | `pip install torch transformers peft trl accelerate bitsandbytes` | NVIDIA GPU, see requirements.txt for CUDA URL |
| Start development server | `python main.py` | Runs on http://127.0.0.1:8000, auto-creates required data directories on first run |

## Architecture
### Stack
- Backend: FastAPI + Uvicorn
- Training: Dual backend — MLX (Apple Silicon) or PyTorch + PEFT + TRL (NVIDIA CUDA)
- Core functionality: Python (crawler, data processing, training, export)
- Frontend: Static HTML/JS served from `static/` directory

### Key Structure
```
├── main.py                  # FastAPI entry point (lifecycle, routes, CORS config)
├── core/                    # Core business logic
│   ├── crawler.py           # Novel crawling + background task manager
│   ├── slicer.py            # Text slicing for training dataset generation
│   ├── data_prep.py         # Shared data loading/cleaning/splitting (backend-agnostic)
│   ├── trainer.py           # Training dispatcher (routes to MLX or PyTorch backend)
│   ├── trainer_mlx.py       # MLX LoRA training backend
│   ├── trainer_torch.py     # PyTorch CUDA LoRA training backend
│   └── exporter.py          # Model merge + export (MLX fuse or PEFT merge_and_unload)
├── routes/                  # API route definitions
│   ├── novels.py            # Novel file management API
│   ├── datasets.py          # Dataset generation API
│   ├── training.py          # Training job management API + /backends detection
│   ├── models.py            # Model test/export/management API (backend-aware)
│   └── crawler.py           # Crawling task management API
├── static/                  # Frontend static files
└── data/                    # All user data (auto-created)
    ├── novels/              # Raw crawled/uploaded novel text
    ├── datasets/            # Processed training datasets
    ├── models/              # Trained models (adapter, merged, GGUF)
    └── runs/                # Training run logs and outputs
```

### Important Patterns
1. **Dual Backend**: Training config includes a `backend` field (`"mlx"` or `"torch"`). The dispatcher in `core/trainer.py` normalizes field names and routes to the appropriate backend module
2. **Shared Data Prep**: `core/data_prep.py` handles dataset loading/filtering/splitting for both backends. MLX writes JSONL files for `mlx_lm`, PyTorch constructs HF `Dataset` objects directly
3. **Background Tasks**: All long-running operations (crawling, slicing, training, export) run via the `TaskManager` singleton in `core/crawler.py`
4. **Training Process**: Training runs in a `multiprocessing.Process` subprocess. Both backends emit the same event format to `events.jsonl` for the WebSocket frontend
5. **Path Handling**: All paths use absolute paths based on `BASE_DIR` from main.py to avoid cwd drift
6. **API Prefix**: All API endpoints are under `/api/` prefix, static frontend served at root
7. **CORS**: Restricted to localhost only by default (no public exposure)
8. **Model Export**: MLX uses `mlx_lm.fuse`, PyTorch uses `PeftModel.merge_and_unload()` + optional GGUF conversion
