"""
routes/datasets.py — 数据集切片、预览、软删除、风格迁移导入、标签管理、固定评测集
"""
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Literal

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field

from core.slicer import slice_novels, import_paired_data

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
    format: Literal["chat", "completion", "text", "style_transfer"] = "chat"
    system_prompt: str = "你是一个写{style}小说的专业作家"


class SoftDeleteRequest(BaseModel):
    excluded: bool


class TagsRequest(BaseModel):
    tags: List[str]


class EvalSetRequest(BaseModel):
    sample_ids: List[str] | None = None
    count: int = 80
    strategy: Literal["random", "stratified"] = "stratified"


class FilterRequest(BaseModel):
    min_token_count: int = 300
    exclude_empty_downgrade: bool = True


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


# ── 风格迁移数据导入 ──

@router.post("/import")
async def import_style_transfer(
    file: UploadFile = File(...),
    style_label: str = Form(...),
):
    """导入风格迁移配对数据 (JSONL: {"user":"结构稿","assistant":"正文"})"""
    if not file.filename or not file.filename.endswith(".jsonl"):
        raise HTTPException(400, "Only .jsonl files are supported")

    content = (await file.read()).decode("utf-8", errors="replace")
    source_name = file.filename

    samples = import_paired_data(
        text=content,
        style_label=style_label,
        source_name=source_name,
    )

    if not samples:
        raise HTTPException(400, "No valid paired samples found in file")

    dataset_id = uuid.uuid4().hex[:10]
    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    _save_meta(dataset_id, {
        "id": dataset_id,
        "style_label": style_label,
        "sample_count": len(samples),
        "format": "style_transfer",
        "source_novels": [source_name],
        "excluded_ids": [],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "eval_set_count": 0,
    })
    return {"dataset_id": dataset_id, "style_label": style_label, "sample_count": len(samples)}


# ── 样本标签管理 ──

_CATEGORY_KEYWORDS = {
    "冲突场景": ["战斗", "击杀", "攻击", "对决", "斩", "搏斗", "厮杀", "交锋", "出手", "袭",
                "刺", "剑", "刀", "拳", "掌", "打", "杀", "战", "斗", "怒"],
    "战争调度": ["军队", "战场", "大军", "阵", "行军", "攻城", "防守", "将领", "兵", "战鼓",
                 "冲锋", "血战", "万军", "号令", "调兵", "出击", "围", "埋伏"],
    "转折场景": ["反转", "震惊", "没想到", "竟然", "原来如此", "揭开", "秘密", "真相", "暗中",
                 "露出", "卧底", "背叛", "算计", "暴露", "发现", "突然"],
    "安静情绪": ["泪", "哭", "沉默", "叹息", "心痛", "温柔", "微笑", "感动", "温暖", "拥抱",
                 "思念", "回忆", "轻轻", "默默", "静静", "低", "柔"],
    "普通过渡": ["第二天", "随后", "过了一会儿", "不久", "接下来", "之后", "过了", "数日",
                 "转眼", "时光", "夜晚", "清晨", "次日", "几天", "路上", "途中"],
    "数字密集": ["万", "亿", "百", "千", "等级", "修为", "境界", "灵石", "金币", "战力",
                 "属性", "数值", "层", "级", "品", "阶"],
}


def _auto_categorize(text: str) -> str:
    scores = {}
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        scores[cat] = score
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else ""


@router.post("/{dataset_id}/categorize")
def categorize_dataset(dataset_id: str):
    """自动分类样本标签"""
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")

    samples = _load_samples(dataset_id)
    dist = {}
    for s in samples:
        text = ""
        if "messages" in s:
            text = s["messages"][-1].get("content", "") if len(s["messages"]) >= 3 else ""
        elif "text" in s:
            text = s.get("text", "")
        elif "completion" in s:
            text = s.get("completion", "")
        cat = _auto_categorize(text)
        s["tags"] = [cat] if cat else []
        dist[cat or "未分类"] = dist.get(cat or "未分类", 0) + 1

    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    return {"distribution": dist, "total": len(samples)}


@router.patch("/{dataset_id}/samples/{sample_id}/tags")
def update_sample_tags(dataset_id: str, sample_id: str, req: TagsRequest):
    """更新单条样本的标签"""
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")

    samples = _load_samples(dataset_id)
    found = False
    for s in samples:
        if s.get("id") == sample_id:
            s["tags"] = req.tags
            found = True
            break
    if not found:
        raise HTTPException(404, "Sample not found")

    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    return {"sample_id": sample_id, "tags": req.tags}


@router.get("/{dataset_id}/tags")
def list_tags(dataset_id: str):
    """汇总所有已用标签及分布"""
    samples = _load_samples(dataset_id)
    dist = {}
    for s in samples:
        for tag in s.get("tags", []):
            if tag:
                dist[tag] = dist.get(tag, 0) + 1
    return {"tags": dist, "total": len(samples)}


# ── 固定评测集 ──

@router.post("/{dataset_id}/eval-set")
def create_eval_set(dataset_id: str, req: EvalSetRequest):
    """创建/更新固定评测集"""
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")

    samples = _load_samples(dataset_id)

    if req.sample_ids:
        selected = [s for s in samples if s.get("id") in req.sample_ids]
    elif req.strategy == "stratified":
        import random
        random.seed(42)
        buckets = {}
        for s in samples:
            tags = s.get("tags", [])
            key = tags[0] if tags else "未分类"
            buckets.setdefault(key, []).append(s)
        selected = []
        per_bucket = max(1, req.count // max(1, len(buckets)))
        for bucket_samples in buckets.values():
            random.shuffle(bucket_samples)
            selected.extend(bucket_samples[:per_bucket])
        selected = selected[:req.count]
    else:
        import random
        random.seed(42)
        shuffled = samples[:]
        random.shuffle(shuffled)
        selected = shuffled[:req.count]

    # 标记 eval_only
    selected_ids = {s["id"] for s in selected}
    for s in samples:
        s["eval_only"] = s.get("id") in selected_ids

    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    meta["eval_set_count"] = len(selected)
    _save_meta(dataset_id, meta)
    return {"eval_set_count": len(selected), "dataset_id": dataset_id}


# ── 质量筛选 ──

@router.post("/{dataset_id}/filter")
def filter_dataset(dataset_id: str, req: FilterRequest):
    """按条件排除低质量样本"""
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")

    samples = _load_samples(dataset_id)
    excluded_set = set(meta.get("excluded_ids", []))
    filtered_count = 0

    for s in samples:
        token_count = s.get("token_count", 0)
        if token_count < req.min_token_count:
            if s["id"] not in excluded_set:
                excluded_set.add(s["id"])
                s["excluded"] = True
                filtered_count += 1

    meta["excluded_ids"] = list(excluded_set)
    _save_meta(dataset_id, meta)
    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    return {"filtered": filtered_count, "total_excluded": len(excluded_set)}


# ── eval_only 标记 ──

@router.patch("/{dataset_id}/samples/{sample_id}/eval-only")
def toggle_eval_only(dataset_id: str, sample_id: str, eval_only: bool = True):
    """标记样本仅用于评测"""
    meta = _load_meta(dataset_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")

    samples = _load_samples(dataset_id)
    found = False
    for s in samples:
        if s.get("id") == sample_id:
            s["eval_only"] = eval_only
            found = True
            break
    if not found:
        raise HTTPException(404, "Sample not found")

    _dataset_path(dataset_id).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples),
        encoding="utf-8",
    )
    eval_count = sum(1 for s in samples if s.get("eval_only"))
    meta["eval_set_count"] = eval_count
    _save_meta(dataset_id, meta)
    return {"sample_id": sample_id, "eval_only": eval_only, "eval_set_count": eval_count}
