"""
core/trainer.py — MLX LoRA 训练封装（子进程执行）
"""
import json
import math
import re
import shutil
import time
from pathlib import Path


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^\w\u4e00-\u9fff\-]", "_", name.strip())
    if not safe:
        raise ValueError("Invalid output_name")
    return safe[:80]


def run_training(config: dict, run_id: str, base_dir: str):
    """在独立子进程中执行训练，所有异常都写入 events.jsonl"""
    base = Path(base_dir)
    events_path = base / "data" / "runs" / run_id / "events.jsonl"
    events_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(event: dict):
        event["ts"] = int(time.time())
        with open(events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    emit({"type": "start", "config": config})

    try:
        _do_training(config, base, emit)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        emit({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": tb})


def _do_training(config: dict, base: Path, emit):
    """实际训练逻辑（MLX LoRA）；所有未捕获异常由 run_training 记录"""
    try:
        import types
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, train
        from mlx_lm.tuner.datasets import CacheDataset, load_dataset
        from mlx_lm.tuner.utils import linear_to_lora_layers
    except ImportError as e:
        emit({"type": "error", "message": f"Import error: {e}. 请安装: pip install 'mlx-lm[train]'"})
        return

    dataset_id = config["dataset_id"]
    dataset_path = base / "data" / "datasets" / f"{dataset_id}.jsonl"
    meta_path = base / "data" / "datasets" / f"{dataset_id}_meta.json"

    if not dataset_path.exists():
        emit({"type": "error", "message": f"Dataset not found: {dataset_id}"})
        return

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

    emit({"type": "info", "message": f"Loaded {len(raw_samples)} samples (excluded {len(excluded_ids)}, eval_only {len(eval_only_samples)})"})

    # 标签分布统计
    tag_dist = {}
    for s in raw_samples + eval_only_samples:
        for tag in s.get("tags", []):
            tag_dist[tag] = tag_dist.get(tag, 0) + 1
    emit({"type": "info", "message": f"Tag distribution: {tag_dist}"})

    if not raw_samples:
        emit({"type": "error", "message": "No training samples after exclusion"})
        return

    # --- 准备 mlx-lm 训练数据目录 ---
    tmp_data_dir = base / "data" / "runs" / config.get("_run_id", "tmp") / "mlx_data"
    tmp_data_dir.mkdir(parents=True, exist_ok=True)

    # 构建干净的 jsonl 样本（去除元数据字段，只保留 mlx-lm 需要的）
    cleaned = []
    for s in raw_samples:
        if fmt in ("chat", "style_transfer"):
            cleaned.append({"messages": s["messages"]})
        elif fmt == "completion":
            cleaned.append({"prompt": s["prompt"], "completion": s["completion"]})
        else:
            cleaned.append({"text": s["text"]})

    # 固定评测集（eval_only 标记的样本）
    test_cleaned = []
    for s in eval_only_samples:
        if fmt in ("chat", "style_transfer"):
            test_cleaned.append({"messages": s["messages"]})
        elif fmt == "completion":
            test_cleaned.append({"prompt": s["prompt"], "completion": s["completion"]})
        else:
            test_cleaned.append({"text": s["text"]})

    val_split = config.get("val_split", 0.05)
    if len(cleaned) >= 10 and 0 < val_split < 1:
        import random
        random.seed(config.get("seed", 42))
        shuffled = cleaned[:]
        random.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_split))
        val_data = shuffled[:n_val]
        train_data = shuffled[n_val:]
    else:
        train_data = cleaned
        n_val = max(1, min(100, len(cleaned) // 100))
        val_data = cleaned[:n_val]
        emit({"type": "info", "message": f"Dataset too small for val split, using minimal val set: {len(val_data)}"})

    # 如果有固定评测集，替换 val_data 为固定评测集（用于跨 checkpoint 对比）
    if test_cleaned:
        val_data = test_cleaned
        emit({"type": "info", "message": f"Using fixed eval set: {len(test_cleaned)} samples"})

    # 写入 train.jsonl / valid.jsonl
    train_jsonl = tmp_data_dir / "train.jsonl"
    train_jsonl.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in train_data),
        encoding="utf-8",
    )
    if val_data:
        valid_jsonl = tmp_data_dir / "valid.jsonl"
        valid_jsonl.write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in val_data),
            encoding="utf-8",
        )

    emit({"type": "info", "message": f"Train={len(train_data)}, Val={len(val_data)}, Test={len(test_cleaned)}"})

    # --- 计算迭代数 ---
    max_seq_length = config.get("max_seq_length", 2048)
    batch_size = config.get("batch_size", 4)
    iters = config.get("iters", -1)
    if iters <= 0:
        token_budget = config.get("token_budget", 10_000_000)
        total_tokens = sum(min(s.get("token_count", max_seq_length), max_seq_length) for s in raw_samples)
        epochs = math.ceil(token_budget / max(total_tokens, 1))
        iters = math.ceil(len(train_data) / batch_size) * max(1, epochs)
        emit({"type": "info", "message": f"Auto iters={iters}"})

    # --- 加载模型 ---
    model_name = config.get("base_model", "Qwen/Qwen2.5-3B-Instruct")
    use_qlora = config.get("use_qlora", False)
    emit({"type": "info", "message": f"Loading model: {model_name}, QLoRA={use_qlora}"})

    if use_qlora:
        # QLoRA: 先量化模型到本地，再加载量化版本
        quantized_dir = base / "data" / "models" / "quantized" / _sanitize_name(model_name.replace("/", "_"))
        if not quantized_dir.exists():
            emit({"type": "info", "message": "Quantizing model for QLoRA (first time only)..."})
            from mlx_lm import convert
            convert(model_name, quantize=True, q_bits=4, mlx_path=str(quantized_dir))
            emit({"type": "info", "message": "Quantization complete"})
        model, tokenizer = load(str(quantized_dir), tokenizer_config={"trust_remote_code": True})
    else:
        model, tokenizer = load(model_name, tokenizer_config={"trust_remote_code": True})

    emit({"type": "info", "message": "Model loaded OK, applying LoRA..."})

    # --- LoRA 配置 ---
    num_layers = config.get("num_layers", 16)
    lora_rank = config.get("lora_rank", 8)
    lora_alpha = config.get("lora_alpha", config.get("lora_scale", 16.0))
    lora_config = {
        "rank": lora_rank,
        "alpha": lora_alpha,
        "scale": lora_alpha,  # 兼容部分 mlx-lm 版本使用 scale 命名
        "dropout": 0.0,
    }

    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_config)

    # 统计可训练参数
    from mlx.utils import tree_flatten
    total_p = sum(v.size for _, v in tree_flatten(model.parameters())) / 1e6
    trainable_p = sum(v.size for _, v in tree_flatten(model.trainable_parameters())) / 1e6
    emit({"type": "info", "message": f"Trainable: {trainable_p:.3f}M / {total_p:.3f}M ({trainable_p/total_p*100:.2f}%)"})

    # --- 准备训练数据集（使用 mlx-lm 的数据加载） ---
    data_args = types.SimpleNamespace(
        data=str(tmp_data_dir),
        train=True,
        test=False,
        hf_dataset=None,
        mask_prompt=False,
    )
    train_set, val_set, _ = load_dataset(data_args, tokenizer)

    emit({"type": "info", "message": "LoRA applied, preparing trainer..."})

    # --- 输出目录 ---
    output_name = _sanitize_name(config.get("output_name", "novel_model"))
    adapter_dir = base / "data" / "models" / "adapter" / output_name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = str(adapter_dir / "adapters.safetensors")

    steps_per_report = min(10, max(1, iters // 100))
    steps_per_eval = min(100, max(10, iters // 10)) if val_data else 0
    save_every = min(200, max(50, iters // 5))

    # --- 进度回调 ---
    start_ts = time.time()

    class EventCallback(TrainingCallback):
        def on_train_loss_report(self, info):
            step = info.get("iteration", 0)
            elapsed = time.time() - start_ts
            eta = int((iters - step) * elapsed / max(step, 1))
            emit({
                "type": "progress",
                "step": step,
                "total_steps": iters,
                "loss": round(info.get("train_loss", 0), 4),
                "val_loss": 0,
                "progress": round(step / iters * 100, 1),
                "eta_seconds": eta,
                "tokens_per_sec": round(info.get("tokens_per_second", 0), 1),
                "peak_mem_gb": round(info.get("peak_memory", 0), 2),
            })

        def on_val_loss_report(self, info):
            step = info.get("iteration", 0)
            elapsed = time.time() - start_ts
            eta = int((iters - step) * elapsed / max(step, 1))
            emit({
                "type": "progress",
                "step": step,
                "total_steps": iters,
                "loss": 0,
                "val_loss": round(info.get("val_loss", 0), 4),
                "progress": round(step / iters * 100, 1),
                "eta_seconds": eta,
            })

    # --- 训练参数 ---
    grad_accumulation = config.get("grad_accumulation_steps", 1)
    base_training_args = dict(
        batch_size=batch_size,
        iters=iters,
        val_batches=25 if val_data else -1,
        steps_per_report=steps_per_report,
        steps_per_eval=steps_per_eval if val_data else 0,
        steps_per_save=save_every,
        adapter_file=adapter_file,
        max_seq_length=max_seq_length,
        grad_checkpoint=config.get("grad_checkpoint", False),
    )
    try:
        training_args = TrainingArgs(
            **base_training_args,
            grad_accumulation_steps=grad_accumulation,
        )
    except TypeError:
        # 兼容旧版 mlx-lm：TrainingArgs 不支持 grad_accumulation_steps
        emit({"type": "warning", "message": "Current mlx-lm does not support grad_accumulation_steps, fallback to 1"})
        training_args = TrainingArgs(**base_training_args)

    learning_rate = config.get("learning_rate", 1e-5)

    # 支持 warmup + cosine 学习率调度
    warmup_steps = int(iters * config.get("warmup_ratio", 0.03))
    if warmup_steps > 0:
        warmup_schedule = optim.schedulers.linear_schedule(
            init=1e-7, end=learning_rate, steps=warmup_steps
        )
        cosine_schedule = optim.schedulers.cosine_decay(
            init=learning_rate, decay_steps=iters - warmup_steps
        )
        lr_schedule = optim.schedulers.join_schedules(
            [warmup_schedule, cosine_schedule], [warmup_steps + 1]
        )
        optimizer = optim.Adam(learning_rate=lr_schedule)
    else:
        optimizer = optim.Adam(learning_rate=learning_rate)

    # 保存 adapter 配置（供后续 fuse 和加载使用）
    adapter_config = {
        "model": model_name,
        "num_layers": num_layers,
        "lora_parameters": lora_config,
        "fine_tune_type": "lora",
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- 开始训练 ---
    resume_file = adapter_file if Path(adapter_file).exists() and Path(adapter_file).stat().st_size > 0 else None
    if resume_file:
        emit({"type": "info", "message": f"Resuming from adapter: {resume_file}"})
        model.load_weights(resume_file, strict=False)

    emit({"type": "info", "message": "Starting MLX LoRA training..."})

    model.train()
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=CacheDataset(train_set),
        val_dataset=CacheDataset(val_set) if val_data else None,
        args=training_args,
        training_callback=EventCallback(),
    )

    # --- 训练完成，保存元信息 ---
    elapsed = int(time.time() - start_ts)
    model_info = {
        "name": output_name,
        "base_model": model_name,
        "style": meta.get("style_label", ""),
        "dataset": dataset_id,
        "train_sample_count": len(train_data),
        "eval_sample_count": len(val_data),
        "tag_distribution": tag_dist,
        "iters": iters,
        "lora_rank": lora_rank,
        "num_layers": num_layers,
        "elapsed_seconds": elapsed,
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    (adapter_dir / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 清理临时训练数据
    try:
        shutil.rmtree(tmp_data_dir, ignore_errors=True)
    except Exception:
        pass

    emit({"type": "done", "message": f"Training complete in {elapsed}s", "model_path": str(adapter_dir)})
