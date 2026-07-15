"""
core/exporter.py — LoRA adapter 合并 + GGUF 导出（支持 MLX 和 PyTorch 双后端）

MLX: mlx_lm.fuse 合并 adapter
Torch: PEFT merge_and_unload 合并，然后转换 GGUF
"""
import json
import traceback
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def export_to_gguf(model_id: str, base_dir: str | None = None) -> dict:
    if base_dir is None:
        base_dir = str(Path(__file__).resolve().parent.parent)
    base = Path(base_dir)
    logs_dir = base / "data" / "models" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"export_{model_id}_{ts}.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    adapter_dir = base / "data" / "models" / "adapter" / model_id
    if not adapter_dir.exists():
        return {"success": False, "error": "Adapter not found", "log_path": str(log_path)}

    info_path = adapter_dir / "model_info.json"
    model_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    backend = model_info.get("backend", "mlx")

    if backend == "torch":
        return _export_torch(model_id, base, model_info, adapter_dir, log_path, log)
    else:
        return _export_mlx(model_id, base, model_info, adapter_dir, log_path, log)


def _export_mlx(model_id, base, model_info, adapter_dir, log_path, log):
    try:
        mlx_lm_ver = version("mlx-lm")
    except PackageNotFoundError:
        mlx_lm_ver = "unknown"

    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.exists():
        return {"success": False, "error": "adapter_config.json not found", "log_path": str(log_path)}

    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    base_model = adapter_config.get("model") or model_info.get("base_model", "")
    if not base_model:
        return {"success": False, "error": "Cannot determine base model", "log_path": str(log_path)}

    fused_dir = base / "data" / "models" / "merged" / model_id
    fused_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    log(f"START MLX export model_id={model_id}, base_model={base_model}")

    try:
        log("Step 1: try python API mlx_lm.fuse")
        from mlx_lm import fuse as mlx_fuse
        mlx_fuse(model=base_model, adapter_path=str(adapter_dir), save_path=str(fused_dir), dequantize=True)
        steps.append("LoRA adapter fused into base model")
    except TypeError:
        log("Step 1 fallback: CLI mlx_lm.fuse")
        result = subprocess.run(
            [sys.executable, "-m", "mlx_lm.fuse", "--model", base_model,
             "--adapter-path", str(adapter_dir), "--save-path", str(fused_dir), "--dequantize"],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            return {"success": False, "error": f"Fuse failed: {result.stderr}", "steps": steps, "log_path": str(log_path)}
        steps.append("LoRA adapter fused (CLI fallback)")
    except Exception as e:
        log(f"Step 1 exception: {e}")
        return {"success": False, "error": f"Fuse failed: {e}", "steps": steps, "log_path": str(log_path)}

    info_path = adapter_dir / "model_info.json"
    model_info["merged"] = {"path": str(fused_dir)}
    model_info["merged_at"] = time.strftime("%Y-%m-%d %H:%M")
    model_info["last_export_log"] = str(log_path)
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"success": True, "steps": steps, "merged": {"path": str(fused_dir)}, "log_path": str(log_path)}


def _export_torch(model_id, base, model_info, adapter_dir, log_path, log):
    base_model = model_info.get("base_model", "")
    if not base_model:
        return {"success": False, "error": "Cannot determine base model", "log_path": str(log_path)}

    fused_dir = base / "data" / "models" / "merged" / model_id
    fused_dir.mkdir(parents=True, exist_ok=True)
    gguf_dir = base / "data" / "models" / "gguf" / model_id
    gguf_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    log(f"START Torch export model_id={model_id}, base_model={base_model}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel, PeftConfig

        log("Step 1: Load base model + merge PEFT adapter")
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
        steps.append("LoRA weights merged into base model")

        log("Step 2: Save merged model")
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        model.save_pretrained(str(fused_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(fused_dir))
        steps.append("Merged model saved")
    except Exception as e:
        log(f"Merge failed: {e}\n{traceback.format_exc()}")
        return {"success": False, "error": f"Merge failed: {e}", "steps": steps, "log_path": str(log_path)}

    info_path = adapter_dir / "model_info.json"
    model_info["merged"] = {"path": str(fused_dir)}
    model_info["merged_at"] = time.strftime("%Y-%m-%d %H:%M")
    model_info["last_export_log"] = str(log_path)
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"success": True, "steps": steps, "merged": {"path": str(fused_dir)}, "log_path": str(log_path)}
