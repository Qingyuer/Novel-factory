"""
core/data_prep.py — 共享数据加载/清洗/拆分（后端无关）
"""
import json
import random
from pathlib import Path


def load_and_prepare_dataset(config: dict, base: Path) -> dict:
    dataset_id = config["dataset_id"]
    dataset_path = base / "data" / "datasets" / f"{dataset_id}.jsonl"
    meta_path = base / "data" / "datasets" / f"{dataset_id}_meta.json"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_id}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    excluded_ids = set(meta.get("excluded_ids", []))
    fmt = meta.get("format", "chat")

    raw_samples = []
    eval_only_samples = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        s = json.loads(line)
        if s.get("id") in excluded_ids:
            continue
        if s.get("eval_only"):
            eval_only_samples.append(s)
        else:
            raw_samples.append(s)

    tag_dist = {}
    for s in raw_samples + eval_only_samples:
        for tag in s.get("tags", []):
            tag_dist[tag] = tag_dist.get(tag, 0) + 1

    if not raw_samples:
        raise ValueError("No training samples after exclusion")

    def _clean(samples):
        cleaned = []
        for s in samples:
            if fmt in ("chat", "style_transfer"):
                cleaned.append({"messages": s["messages"]})
            elif fmt == "completion":
                cleaned.append({"prompt": s["prompt"], "completion": s["completion"]})
            else:
                cleaned.append({"text": s["text"]})
        return cleaned

    train_data = _clean(raw_samples)
    test_data = _clean(eval_only_samples)

    val_split = config.get("val_split", 0.05)
    if len(train_data) >= 10 and 0 < val_split < 1:
        rng = random.Random(config.get("seed", 42))
        shuffled = train_data[:]
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_split))
        val_data = shuffled[:n_val]
        train_data = shuffled[n_val:]
    else:
        n_val = max(1, min(100, len(train_data) // 100))
        val_data = train_data[:n_val]

    if test_data:
        val_data = test_data

    return {
        "train_samples": train_data,
        "val_samples": val_data,
        "eval_only_count": len(eval_only_samples),
        "excluded_count": len(excluded_ids),
        "format": fmt,
        "meta": meta,
        "tag_distribution": tag_dist,
        "dataset_id": dataset_id,
    }
