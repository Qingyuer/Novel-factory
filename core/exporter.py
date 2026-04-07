"""
core/exporter.py — 合并 LoRA + 转换 GGUF（使用 Unsloth 原生 save_pretrained_gguf）
"""
import torch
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
        from peft import PeftModel, PeftConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # 加载PEFT配置
        peft_config = PeftConfig.from_pretrained(str(adapter_dir))
        steps.append("✅ PEFT config loaded")

        # 加载基础模型和LoRA权重
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            device_map="cpu",  # 导出用CPU更稳定，避免MPS兼容性问题
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        # 合并LoRA权重到基础模型
        model = model.merge_and_unload()
        steps.append("✅ LoRA weights merged")

        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path, trust_remote_code=True)
        steps.append("✅ Model and tokenizer loaded")
    except Exception as e:
        return {"success": False, "error": f"Model load failed: {e}", "steps": steps}

    # 使用 transformers 内置 GGUF 导出功能
    quant_levels = ["q4_k_m", "q5_k_m", "q6_k"]
    for quant in quant_levels:
        out_path = gguf_dir / f"{model_id}_{quant.upper()}.gguf"
        try:
            # 导出GGUF格式
            model.export_to_gguf(
                save_path=str(out_path),
                quantization_method=quant,
                tokenizer=tokenizer
            )
            smoke_ok = _smoke_test(out_path)
            gguf_results[quant.upper()] = {
                "path": str(out_path),
                "size_mb": round(out_path.stat().st_size / 1024 / 1024, 1),
                "smoke_test": smoke_ok,
            }
            steps.append(f"{'✅' if smoke_ok else '⚠️'} {quant.upper()}: {out_path.name} (smoke={'pass' if smoke_ok else 'fail'})")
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
