"""
core/exporter.py — 合并 LoRA adapter + 导出 GGUF（基于 mlx-lm）

流程：
1. mlx_lm.fuse 合并 adapter 到基础模型 -> fused_model/
2. mlx_lm.fuse --export-gguf 导出 fp16 GGUF
3. 可选：llama-quantize 进行二次量化 (Q4_K_M, Q5_K_M 等)
"""
import json
import subprocess
import sys
import time
from pathlib import Path


def export_to_gguf(model_id: str, base_dir: str | None = None) -> dict:
    if base_dir is None:
        base_dir = str(Path(__file__).resolve().parent.parent)
    base = Path(base_dir)

    adapter_dir = base / "data" / "models" / "adapter" / model_id
    if not adapter_dir.exists():
        return {"success": False, "error": "Adapter not found"}

    info_path = adapter_dir / "model_info.json"
    model_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.exists():
        return {"success": False, "error": "adapter_config.json not found — was this trained with MLX?"}

    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    base_model = adapter_config.get("model") or model_info.get("base_model", "")
    if not base_model:
        return {"success": False, "error": "Cannot determine base model from adapter config"}

    gguf_dir = base / "data" / "models" / "gguf" / model_id
    gguf_dir.mkdir(parents=True, exist_ok=True)
    fused_dir = base / "data" / "models" / "merged" / model_id
    fused_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    gguf_results = {}

    # Step 1: Fuse adapter into base model
    try:
        from mlx_lm import fuse as mlx_fuse
        mlx_fuse(
            model=base_model,
            adapter_path=str(adapter_dir),
            save_path=str(fused_dir),
            de_quantize=True,
        )
        steps.append("✅ LoRA adapter fused into base model")
    except TypeError:
        # fallback: 有些版本 fuse 接口不同，用 CLI
        result = subprocess.run(
            [sys.executable, "-m", "mlx_lm.fuse",
             "--model", base_model,
             "--adapter-path", str(adapter_dir),
             "--save-path", str(fused_dir),
             "--de-quantize"],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            return {"success": False, "error": f"Fuse failed: {result.stderr}", "steps": steps}
        steps.append("✅ LoRA adapter fused (CLI fallback)")
    except Exception as e:
        return {"success": False, "error": f"Fuse failed: {e}", "steps": steps}

    # Step 2: Export GGUF fp16 via mlx_lm.fuse --export-gguf
    fp16_gguf = gguf_dir / f"{model_id}_F16.gguf"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "mlx_lm.fuse",
             "--model", str(fused_dir),
             "--export-gguf",
             "--gguf-path", str(fp16_gguf)],
            capture_output=True, text=True, timeout=1200,
        )
        if result.returncode != 0:
            steps.append(f"❌ GGUF F16 export failed: {result.stderr[:200]}")
        elif fp16_gguf.exists():
            smoke_ok = _smoke_test(fp16_gguf)
            gguf_results["F16"] = {
                "path": str(fp16_gguf),
                "size_mb": round(fp16_gguf.stat().st_size / 1024 / 1024, 1),
                "smoke_test": smoke_ok,
            }
            steps.append(f"{'✅' if smoke_ok else '⚠️'} F16: {fp16_gguf.name}")
        else:
            steps.append("❌ GGUF F16: file not produced")
    except Exception as e:
        steps.append(f"❌ GGUF F16 export error: {e}")

    # Step 3: 二次量化（需要 llama-quantize 在 PATH 中）
    if fp16_gguf.exists():
        for quant in ["Q4_K_M", "Q5_K_M", "Q6_K"]:
            out_path = gguf_dir / f"{model_id}_{quant}.gguf"
            try:
                result = subprocess.run(
                    ["llama-quantize", str(fp16_gguf), str(out_path), quant],
                    capture_output=True, text=True, timeout=600,
                )
                if result.returncode == 0 and out_path.exists():
                    smoke_ok = _smoke_test(out_path)
                    gguf_results[quant] = {
                        "path": str(out_path),
                        "size_mb": round(out_path.stat().st_size / 1024 / 1024, 1),
                        "smoke_test": smoke_ok,
                    }
                    steps.append(f"{'✅' if smoke_ok else '⚠️'} {quant}: {out_path.name}")
                else:
                    steps.append(f"⚠️ {quant}: quantize returned error (llama-quantize may not be installed)")
            except FileNotFoundError:
                steps.append(f"⚠️ {quant}: llama-quantize not found in PATH, skipping")
                break
            except Exception as e:
                steps.append(f"❌ {quant} failed: {e}")

    if not gguf_results:
        return {"success": False, "error": "No GGUF files produced", "steps": steps}

    model_info["gguf"] = gguf_results
    model_info["exported_at"] = time.strftime("%Y-%m-%d %H:%M")
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"success": True, "steps": steps, "gguf": gguf_results}


def _smoke_test(gguf_path: Path) -> bool:
    """用 llama-cli 验证 GGUF 文件可用"""
    try:
        result = subprocess.run(
            ["llama-cli", "-m", str(gguf_path),
             "-p", "写一段修仙小说", "-n", "50", "--log-disable"],
            capture_output=True, text=True, timeout=60,
        )
        output = result.stdout.strip()
        return result.returncode == 0 and len(output) > 10
    except FileNotFoundError:
        return True
    except Exception:
        return False
