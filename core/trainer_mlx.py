"""
core/trainer_mlx.py — MLX LoRA 训练后端
"""
import json
import math
import re
import shutil
import time
from pathlib import Path

from core.data_prep import load_and_prepare_dataset


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^\w一-鿿\-]", "_", name.strip())
    if not safe:
        raise ValueError("Invalid output_name")
    return safe[:80]


def _do_training(config: dict, base: Path, emit):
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

    # --- 共享数据准备 ---
    try:
        data = load_and_prepare_dataset(config, base)
    except (FileNotFoundError, ValueError) as e:
        emit({"type": "error", "message": str(e)})
        return

    emit({"type": "info", "message": f"Loaded {len(data['train_samples'])} samples (excluded {data['excluded_count']}, eval_only {data['eval_only_count']})"})
    emit({"type": "info", "message": f"Tag distribution: {data['tag_distribution']}"})

    # --- 写入 mlx-lm 需要的 JSONL 文件 ---
    tmp_data_dir = base / "data" / "runs" / config.get("_run_id", "tmp") / "mlx_data"
    tmp_data_dir.mkdir(parents=True, exist_ok=True)

    train_data = data["train_samples"]
    val_data = data["val_samples"]

    (tmp_data_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in train_data), encoding="utf-8"
    )
    if val_data:
        (tmp_data_dir / "valid.jsonl").write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in val_data), encoding="utf-8"
        )

    emit({"type": "info", "message": f"Train={len(train_data)}, Val={len(val_data)}, Test={data['eval_only_count']}"})

    # --- 计算迭代数 ---
    max_seq_length = config.get("max_seq_length", 2048)
    batch_size = config.get("batch_size", 4)
    iters = config.get("iters", -1)
    if iters <= 0:
        token_budget = config.get("token_budget", 10_000_000)
        dataset_path = base / "data" / "datasets" / f"{data['dataset_id']}.jsonl"
        raw_count = sum(1 for _ in dataset_path.read_text(encoding="utf-8").splitlines() if _.strip())
        total_tokens = raw_count * max_seq_length
        epochs = math.ceil(token_budget / max(total_tokens, 1))
        iters = math.ceil(len(train_data) / batch_size) * max(1, epochs)
        emit({"type": "info", "message": f"Auto iters={iters}"})

    # --- 加载模型 ---
    model_name = config.get("base_model", "Qwen/Qwen2.5-3B-Instruct")
    use_qlora = config.get("use_qlora", False)
    emit({"type": "info", "message": f"Loading model: {model_name}, QLoRA={use_qlora}"})

    if use_qlora:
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
        "scale": lora_alpha,
        "dropout": 0.0,
    }

    model.freeze()
    linear_to_lora_layers(model, num_layers, lora_config)

    from mlx.utils import tree_flatten
    total_p = sum(v.size for _, v in tree_flatten(model.parameters())) / 1e6
    trainable_p = sum(v.size for _, v in tree_flatten(model.trainable_parameters())) / 1e6
    emit({"type": "info", "message": f"Trainable: {trainable_p:.3f}M / {total_p:.3f}M ({trainable_p/total_p*100:.2f}%)"})

    # --- 加载训练数据集 ---
    data_args = types.SimpleNamespace(
        data=str(tmp_data_dir), train=True, test=False, hf_dataset=None, mask_prompt=False,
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
        training_args = TrainingArgs(**base_training_args, grad_accumulation_steps=grad_accumulation)
    except TypeError:
        emit({"type": "warning", "message": "Current mlx-lm does not support grad_accumulation_steps, fallback to 1"})
        training_args = TrainingArgs(**base_training_args)

    learning_rate = config.get("learning_rate", 1e-5)
    warmup_steps = int(iters * config.get("warmup_ratio", 0.03))
    if warmup_steps > 0:
        warmup_schedule = optim.schedulers.linear_schedule(init=1e-7, end=learning_rate, steps=warmup_steps)
        cosine_schedule = optim.schedulers.cosine_decay(init=learning_rate, decay_steps=iters - warmup_steps)
        lr_schedule = optim.schedulers.join_schedules([warmup_schedule, cosine_schedule], [warmup_steps + 1])
        optimizer = optim.Adam(learning_rate=lr_schedule)
    else:
        optimizer = optim.Adam(learning_rate=learning_rate)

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

    # --- 训练完成 ---
    elapsed = int(time.time() - start_ts)
    model_info = {
        "name": output_name,
        "base_model": model_name,
        "backend": "mlx",
        "style": data["meta"].get("style_label", ""),
        "dataset": data["dataset_id"],
        "train_sample_count": len(train_data),
        "eval_sample_count": len(val_data),
        "tag_distribution": data["tag_distribution"],
        "iters": iters,
        "lora_rank": lora_rank,
        "num_layers": num_layers,
        "elapsed_seconds": elapsed,
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    (adapter_dir / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        shutil.rmtree(tmp_data_dir, ignore_errors=True)
    except Exception:
        pass

    emit({"type": "done", "message": f"Training complete in {elapsed}s", "model_path": str(adapter_dir)})
