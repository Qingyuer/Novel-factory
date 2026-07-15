"""
routes/models.py — 模型库（adapter/merged/gguf 三层）
"""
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

    for f in sorted(GGUF_DIR.rglob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True):
        size_mb = f.stat().st_size / (1024 * 1024)
        quant = "unknown"
        for q in ["F16", "Q4_K_M", "Q5_K_M", "Q6_K", "Q4", "Q8"]:
            if q in f.name.upper():
                quant = q
                break
        result["gguf"].append({
            "id": f.stem,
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
    adapter_dir = ADAPTER_DIR / model_id
    if not adapter_dir.exists():
        raise HTTPException(404, "Model not found")

    info_path = adapter_dir / "model_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    backend = info.get("backend", "mlx")

    if backend == "torch":
        return _test_torch_model(model_id, req, adapter_dir, info)
    else:
        return _test_mlx_model(model_id, req, adapter_dir, info)


def _test_mlx_model(model_id: str, req: TestRequest, adapter_dir: Path, info: dict):
    try:
        from mlx_lm import load, generate

        base_model = info.get("base_model", "")
        if not base_model:
            config_path = adapter_dir / "adapter_config.json"
            if config_path.exists():
                base_model = json.loads(config_path.read_text(encoding="utf-8")).get("model", "")
        if not base_model:
            raise HTTPException(400, "Cannot determine base model for this adapter")

        model, tokenizer = load(
            base_model,
            adapter_path=str(adapter_dir),
            tokenizer_config={"trust_remote_code": True},
        )

        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": "你是一个写小说的专业作家"},
                {"role": "user", "content": req.prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = req.prompt

        generated = generate(model, tokenizer, prompt=prompt_text, max_tokens=req.max_new_tokens, temp=0.8)
        return {"result": generated, "model_id": model_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


def _test_torch_model(model_id: str, req: TestRequest, adapter_dir: Path, info: dict):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        base_model = info.get("base_model", "")
        if not base_model:
            raise HTTPException(400, "Cannot determine base model for this adapter")

        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()

        messages = [
            {"role": "system", "content": "你是一个写小说的专业作家"},
            {"role": "user", "content": req.prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=req.max_new_tokens, temperature=0.8, do_sample=True)
        generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return {"result": generated, "model_id": model_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@router.post("/{model_id}/export")
def export_model(model_id: str, background_tasks: BackgroundTasks):
    adapter_dir = ADAPTER_DIR / model_id
    if not adapter_dir.exists():
        raise HTTPException(404, "Model not found")
    result = export_to_gguf(model_id, base_dir=str(BASE_DIR))
    if not result.get("success"):
        raise HTTPException(500, {
            "error": result.get("error", "Export failed"),
            "steps": result.get("steps", []),
            "log_path": result.get("log_path"),
        })
    return result


@router.delete("/{model_id}")
def delete_model(model_id: str, layer: str = "adapter"):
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
        matched = list(GGUF_DIR.rglob(f"{model_id}.gguf"))
        if matched:
            for f in matched:
                f.unlink()
            return {"deleted": model_id, "layer": "gguf", "files": len(matched)}
    else:
        raise HTTPException(400, "Invalid layer, must be adapter/merged/gguf")
    raise HTTPException(404, "Model not found")
