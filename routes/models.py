"""
routes/models.py — 模型库（adapter/merged/gguf 三层）
"""
import torch
import json
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

from core.exporter import export_to_gguf

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
ADAPTER_DIR = BASE_DIR / "data" / "models" / "adapter"
MERGED_DIR = BASE_DIR / "data" / "models" / "merged"
GGUF_DIR = BASE_DIR / "data" / "models" / "gguf"

# 防止并发推理 OOM
_inference_lock = None


class TestRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 300


@router.get("")
def list_models():
    result = {"adapter": [], "merged": [], "gguf": []}

    for d in sorted(ADAPTER_DIR.glob("*/"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        info_path = d / "model_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"name": d.name}
        info.update({"layer": "adapter", "path": str(d), "id": d.name})
        result["adapter"].append(info)

    for d in sorted(MERGED_DIR.glob("*/"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        result["merged"].append({"name": d.name, "id": d.name, "path": str(d), "layer": "merged"})

    # [P2 Fix] GGUF 列表以文件为单位，删除也以文件为单位（id = 文件名不含扩展名）
    for f in sorted(GGUF_DIR.rglob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True):
        size_mb = f.stat().st_size / (1024 * 1024)
        quant = "unknown"
        for q in ["Q4_K_M", "Q5_K_M", "Q6_K", "Q4", "Q8"]:
            if q in f.name.upper():
                quant = q
                break
        result["gguf"].append({
            "id": f.stem,           # 以文件 stem 为 id
            "name": f.stem,
            "file": f.name,
            "path": str(f),
            "quant": quant,
            "size_mb": round(size_mb, 1),
            "layer": "gguf",
        })

    return result


@router.post("/{model_id}/test")
def test_model(model_id: str, req: TestRequest):
    """[P2 Note] 每次请求都加载模型，建议单独用 Ollama 跑推理以避免 OOM"""
    adapter_dir = ADAPTER_DIR / model_id
    if not adapter_dir.exists():
        raise HTTPException(404, "Model not found")
    try:
        from peft import PeftModel, PeftConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # 加载PEFT配置和模型
        peft_config = PeftConfig.from_pretrained(str(adapter_dir))
        # 加载基础模型
        model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            device_map="mps",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            load_in_4bit=True
        )
        # 加载LoRA权重
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path, trust_remote_code=True)

        info_path = adapter_dir / "model_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        base_model = info.get("base_model", "")

        if "qwen" in base_model.lower():
            messages = [
                {"role": "system", "content": "你是一个写小说的专业作家"},
                {"role": "user", "content": req.prompt},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to("cuda")
        else:
            inputs = tokenizer([req.prompt], return_tensors="pt").to("cuda")

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=req.max_new_tokens,
                                     temperature=0.8, do_sample=True)
        generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return {"result": generated, "model_id": model_id}
    except Exception as e:
        raise HTTPException(500, str(e))


@router.post("/{model_id}/export")
def export_model(model_id: str, background_tasks: BackgroundTasks):
    adapter_dir = ADAPTER_DIR / model_id
    if not adapter_dir.exists():
        raise HTTPException(404, "Model not found")
    # 同步执行（长任务，前端显示 loading）
    result = export_to_gguf(model_id, base_dir=str(BASE_DIR))
    if not result.get("success"):
        raise HTTPException(500, result.get("error", "Export failed"))
    return result


@router.delete("/{model_id}")
def delete_model(model_id: str, layer: str = "adapter"):
    """
    [P2 Fix] adapter/merged 按目录删；gguf 按文件名删（model_id = file stem）
    """
    if layer == "adapter":
        target = ADAPTER_DIR / model_id
        if target.exists():
            shutil.rmtree(target)
            return {"deleted": model_id, "layer": "adapter"}
    elif layer == "merged":
        target = MERGED_DIR / model_id
        if target.exists():
            shutil.rmtree(target)
            return {"deleted": model_id, "layer": "merged"}
    elif layer == "gguf":
        # 找到所有匹配 stem 的 gguf 文件
        matched = list(GGUF_DIR.rglob(f"{model_id}.gguf"))
        if matched:
            for f in matched:
                f.unlink()
            return {"deleted": model_id, "layer": "gguf", "files": len(matched)}
    else:
        raise HTTPException(400, "Invalid layer, must be adapter/merged/gguf")
    raise HTTPException(404, "Model not found")
