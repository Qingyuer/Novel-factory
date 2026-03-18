"""
routes/datasets.py — 数据集切片、预览、软删除
"""
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.slicer import slice_novels

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
NOVELS_DIR = BASE_DIR / "data" / "novels"
DATASETS_DIR = BASE_DIR / "data" / "datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)


def _sanitize_label(label: str) -> str:
    """[P1 Fix] 只保留安全字符，防止路径穿越"""
    safe = re.sub(r"[^\w\u4e00-\u9fff\-]", "_", label.strip())
    if not safe:
        raise HTTPException(400, "Invalid style_label")
    return safe[:50]


class SliceRequest(BaseModel):
    novel_ids: List[str]
    style_label: str
    # [P2 Fix] 加约束
    chunk_size: int = Field(default=2000, gt=0, le=8000)
    overlap: int = Field(default=200, ge=0, le=1000)
    format: Literal["chat", "completion", "text"] = "chat"
    system_prompt: str = "你是一个写{style}小说的专业作家"


class SoftDeleteRequest(BaseModel):
    excluded: bool


def _novels_id_to_path(novel_id: str) -> Path | None:
    import hashlib
    for f in NOVELS_DIR.glob("*.txt"):
        if hashlib.md5(f.name.encode()).hexdigest()[:12] == novel_id:
            return f
    return None


def _dataset_path(dataset_id: str) -> Path:
    return DATASETS_DIR / f"{dataset_id}.jsonl"


def _meta_path(dataset_id: str) -> Path:
    return DATASETS_DIR / f"{dataset_id}_meta.json"


def _load_meta(dataset_id: str) -> dict:
    mp = _meta_path(dataset_id)
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {}


def _save_meta(dataset_id: str, meta: dict):
    _meta_path(dataset_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_samples(dataset_id: str) -> List[dict]:
    dp = _dataset_path(dataset_id)
    if not dp.exists():
        return []
    return [json.loads(l) for l in dp.read_text(encoding="utf-8").splitlines() if l.strip()]


@router.post("/slice")
def slice_dataset(req: SliceRequest):
    novel_paths = [_novels_id_to_path(nid) for nid in req.novel_ids]
    novel_paths = [p for p in novel_paths if p is not None]
    if not novel_paths:
        raise HTTPException(400, "No valid novel files found")

    samples = slice_novels(
        novel_paths=novel_paths,
        style_label=req.style_label,
        chunk_size=req.chunk_size,
        overlap=req.overlap,
        format=req.format,
        system_prompt=req.system_prompt,
    )

    # [P2 Fix] 空样本直接报错，不落盘
    if not samples:
        raise HTTPException(400, "No samples generated — check chunk_size and novel content")

    # [P1 Fix] 使用 UUID 作为 dataset_id，而非 style_label 直接进路径
    dataset_id = uuid.uuid4().hex[:10]
    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    _save_meta(dataset_id, {
        "id": dataset_id,
        "style_label": req.style_label,
        "sample_count": len(samples),
        "format": req.format,
        "source_novels": [p.name for p in novel_paths],
        "excluded_ids": [],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    return {"dataset_id": dataset_id, "style_label": req.style_label, "sample_count": len(samples)}


@router.get("")
def list_datasets():
    result = []
    for mp in DATASETS_DIR.glob("*_meta.json"):
        try:
            result.append(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            pass
    return sorted(result, key=lambda x: x.get("created_at", ""), reverse=True)


@router.get("/{dataset_id}/preview")
def preview_dataset(dataset_id: str):
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")
    excluded = set(meta.get("excluded_ids", []))
    samples = _load_samples(dataset_id)
    # [P2 Fix] 预览中标注 excluded 状态，不过滤（让前端显示软删除标记）
    for s in samples:
        s["excluded"] = s.get("id") in excluded
    return samples[:30]


@router.patch("/{dataset_id}/samples/{sample_id}")
def soft_delete_sample(dataset_id: str, sample_id: str, req: SoftDeleteRequest):
    # [P2 Fix] 校验 dataset 存在
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")
    # [P2 Fix] 校验 sample_id 存在
    samples = _load_samples(dataset_id)
    valid_ids = {s.get("id") for s in samples}
    if sample_id not in valid_ids:
        raise HTTPException(404, "Sample not found")

    excluded_set = set(meta.get("excluded_ids", []))
    if req.excluded:
        excluded_set.add(sample_id)
    else:
        excluded_set.discard(sample_id)
    meta["excluded_ids"] = list(excluded_set)
    _save_meta(dataset_id, meta)
    return {"sample_id": sample_id, "excluded": req.excluded}
