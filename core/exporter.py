"""
core/exporter.py — 仅执行 LoRA adapter 合并（基于 mlx-lm）

流程：
1. mlx_lm.fuse 合并 adapter 到基础模型 -> fused_model/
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

    try:
        mlx_lm_ver = version("mlx-lm")
    except PackageNotFoundError:
        mlx_lm_ver = "unknown"

    adapter_dir = base / "data" / "models" / "adapter" / model_id
    if not adapter_dir.exists():
        log(f"ERROR Adapter not found: {adapter_dir}")
        return {"success": False, "error": "Adapter not found", "log_path": str(log_path)}

    info_path = adapter_dir / "model_info.json"
    model_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.exists():
        log(f"ERROR adapter_config.json not found: {adapter_config_path}")
        return {
            "success": False,
            "error": "adapter_config.json not found — was this trained with MLX?",
            "log_path": str(log_path),
        }

    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    base_model = adapter_config.get("model") or model_info.get("base_model", "")
    if not base_model:
        log("ERROR Cannot determine base model from adapter config/model_info")
        return {
            "success": False,
            "error": "Cannot determine base model from adapter config",
            "log_path": str(log_path),
        }

    fused_dir = base / "data" / "models" / "merged" / model_id
    fused_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    log(f"START export model_id={model_id}")
    log(f"adapter_dir={adapter_dir}")
    log(f"fused_dir={fused_dir}")
    log(f"base_model={base_model}")
    log(f"mlx-lm version={mlx_lm_ver}")

    # Step 1: Fuse adapter into base model
    try:
        log("Step 1: try python API mlx_lm.fuse")
        from mlx_lm import fuse as mlx_fuse
        mlx_fuse(
            model=base_model,
            adapter_path=str(adapter_dir),
            save_path=str(fused_dir),
            dequantize=True,
        )
        steps.append("✅ LoRA adapter fused into base model")
        log("Step 1 OK: LoRA adapter fused via Python API")
    except TypeError:
        # fallback: 有些版本 fuse 接口不同，用 CLI
        log("Step 1 fallback: API signature mismatch, use CLI mlx_lm.fuse")
        result = subprocess.run(
            [sys.executable, "-m", "mlx_lm.fuse",
             "--model", base_model,
             "--adapter-path", str(adapter_dir),
             "--save-path", str(fused_dir),
             "--dequantize"],
            capture_output=True, text=True, timeout=600,
        )
        log(f"Step 1 CLI returncode={result.returncode}")
        if result.stdout:
            log(f"Step 1 CLI stdout:\n{result.stdout.strip()}")
        if result.stderr:
            log(f"Step 1 CLI stderr:\n{result.stderr.strip()}")
        if result.returncode != 0:
            return {
                "success": False,
                "error": f"Fuse failed: {result.stderr}",
                "steps": steps,
                "log_path": str(log_path),
            }
        steps.append("✅ LoRA adapter fused (CLI fallback)")
    except Exception as e:
        log(f"Step 1 exception: {e}")
        log(traceback.format_exc())
        return {
            "success": False,
            "error": f"Fuse failed: {e}",
            "steps": steps,
            "log_path": str(log_path),
        }

    model_info["merged"] = {
        "path": str(fused_dir),
    }
    model_info["merged_at"] = time.strftime("%Y-%m-%d %H:%M")
    model_info["last_export_log"] = str(log_path)
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
    log("SUCCESS: merge finished")

    return {
        "success": True,
        "steps": steps,
        "merged": {"path": str(fused_dir)},
        "log_path": str(log_path),
    }
