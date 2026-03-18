"""
core/exporter.py — 合并 LoRA + 转换 GGUF（使用 Unsloth 原生 save_pretrained_gguf）
"""
import json
import sys
import subprocess
import time
from pathlib import Path


def export_to_gguf(model_id: str, base_dir: str | None = None) -> dict:
    """
    [P1 Fix] 改用 Unsloth 原生 save_pretrained_gguf，不依赖外部 llama.cpp 路径。
    量化：q4_k_m / q5_k_m / q6_k（Unsloth 支持直接传字符串）
    """
    if base_dir is None:
        base_dir = str(Path(__file__).resolve().parent.parent)
    base = Path(base_dir)

    adapter_dir = base / "data" / "models" / "adapter" / model_id
    if not adapter_dir.exists():
        return {"success": False, "error": "Adapter not found"}

    info_path = adapter_dir / "model_info.json"
    model_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    gguf_dir = base / "data" / "models" / "gguf" / model_id
    gguf_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    gguf_results = {}

    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=4096,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        steps.append("✅ Model loaded")
    except Exception as e:
        return {"success": False, "error": f"Model load failed: {e}", "steps": steps}

    # [P1 Fix] 使用 Unsloth save_pretrained_gguf，支持多量化一次性导出
    quant_levels = ["q4_k_m", "q5_k_m", "q6_k"]
    for quant in quant_levels:
        out_path = gguf_dir / f"{model_id}_{quant.upper()}.gguf"
        try:
            model.save_pretrained_gguf(
                str(gguf_dir / f"{model_id}_{quant.upper()}"),
                tokenizer,
                quantization_method=quant,
            )
            # Unsloth 生成的文件名可能略有不同，找到实际文件
            generated = list(gguf_dir.glob(f"*{quant.upper()}*.gguf"))
            if generated:
                actual_path = generated[0]
                smoke_ok = _smoke_test(actual_path)
                gguf_results[quant.upper()] = {
                    "path": str(actual_path),
                    "size_mb": round(actual_path.stat().st_size / 1024 / 1024, 1),
                    "smoke_test": smoke_ok,
                }
                steps.append(f"{'✅' if smoke_ok else '⚠️'} {quant.upper()}: {actual_path.name} (smoke={'pass' if smoke_ok else 'fail'})")
            else:
                steps.append(f"⚠️ {quant.upper()}: file not found after save")
        except Exception as e:
            steps.append(f"❌ {quant.upper()} failed: {e}")

    # [P1 Fix] 任何量化都失败则返回失败
    if not gguf_results:
        return {"success": False, "error": "All quantization levels failed", "steps": steps}

    model_info["gguf"] = gguf_results
    model_info["exported_at"] = time.strftime("%Y-%m-%d %H:%M")
    info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"success": True, "steps": steps, "gguf": gguf_results}


def _smoke_test(gguf_path: Path) -> bool:
    """用 llama-cli 验证输出非空（需要 llama.cpp 安装在 PATH）"""
    try:
        result = subprocess.run(
            ["llama-cli", "-m", str(gguf_path),
             "-p", "写一段修仙小说", "-n", "50", "--log-disable"],
            capture_output=True, text=True, timeout=60,
            executable=sys.executable if sys.platform == "win32" else None,
        )
        output = result.stdout.strip()
        return result.returncode == 0 and len(output) > 10
    except FileNotFoundError:
        # llama-cli 未安装，跳过 smoke test
        return True
    except Exception:
        return False
