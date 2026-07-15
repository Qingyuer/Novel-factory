"""
core/trainer.py — 训练分发器（按 backend 派发到 MLX 或 PyTorch 后端）
"""
import json
import time
from pathlib import Path


def _normalize_config(config: dict) -> dict:
    cfg = dict(config)
    backend = cfg.get("backend", "mlx")
    cfg["_backend"] = backend

    if backend == "torch":
        cfg.setdefault("lora_r", cfg.get("lora_rank", 8))
        cfg.setdefault("lora_alpha", cfg.get("lora_scale", 16.0))
        cfg.setdefault("max_steps", cfg.get("iters", -1))
        cfg.setdefault("per_device_train_batch_size", cfg.get("batch_size", 2))
        cfg.setdefault("load_in_4bit", cfg.get("use_qlora", False))
        cfg.setdefault("gradient_checkpointing", cfg.get("grad_checkpoint", False))
        cfg.setdefault("target_modules", "all-linear")

    return cfg


def run_training(config: dict, run_id: str, base_dir: str):
    base = Path(base_dir)
    events_path = base / "data" / "runs" / run_id / "events.jsonl"
    events_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(event: dict):
        event["ts"] = int(time.time())
        with open(events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    config = _normalize_config(config)
    backend = config.get("_backend", "mlx")
    emit({"type": "start", "config": {k: v for k, v in config.items() if not k.startswith("_")}})

    try:
        if backend == "torch":
            from core.trainer_torch import _do_training
        else:
            from core.trainer_mlx import _do_training
        _do_training(config, base, emit)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        emit({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": tb})
