"""
core/trainer_torch.py — PyTorch CUDA LoRA 训练后端
"""
import json
import math
import re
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
        import torch
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
        from trl import SFTTrainer, SFTConfig
        from datasets import Dataset
    except ImportError as e:
        emit({"type": "error", "message": f"Import error: {e}. Install: pip install torch transformers peft trl accelerate bitsandbytes"})
        return

    if not torch.cuda.is_available():
        emit({"type": "error", "message": "CUDA not available. PyTorch backend requires an NVIDIA GPU."})
        return

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    emit({"type": "info", "message": f"CUDA device: {gpu_name}, VRAM: {gpu_mem:.1f} GB"})

    # --- 共享数据准备 ---
    try:
        data = load_and_prepare_dataset(config, base)
    except (FileNotFoundError, ValueError) as e:
        emit({"type": "error", "message": str(e)})
        return

    emit({"type": "info", "message": f"Loaded {len(data['train_samples'])} samples (excluded {data['excluded_count']}, eval_only {data['eval_only_count']})"})
    emit({"type": "info", "message": f"Tag distribution: {data['tag_distribution']}"})

    train_data = data["train_samples"]
    val_data = data["val_samples"]
    fmt = data["format"]

    train_ds = Dataset.from_list(train_data)
    val_ds = Dataset.from_list(val_data) if val_data else None

    emit({"type": "info", "message": f"Train={len(train_ds)}, Val={len(val_ds) if val_ds else 0}"})

    # --- 计算 max_steps ---
    max_seq_length = config.get("max_seq_length", 2048)
    batch_size = config.get("per_device_train_batch_size", config.get("batch_size", 2))
    max_steps = config.get("max_steps", config.get("iters", -1))
    if max_steps <= 0:
        token_budget = config.get("token_budget", 10_000_000)
        dataset_path = base / "data" / "datasets" / f"{data['dataset_id']}.jsonl"
        raw_count = sum(1 for _ in dataset_path.read_text(encoding="utf-8").splitlines() if _.strip())
        total_tokens = raw_count * max_seq_length
        epochs = math.ceil(token_budget / max(total_tokens, 1))
        max_steps = math.ceil(len(train_data) / batch_size) * max(1, epochs)
        emit({"type": "info", "message": f"Auto max_steps={max_steps}"})

    # --- 加载模型 ---
    base_model = config.get("base_model", "Qwen/Qwen2.5-3B-Instruct")
    load_in_4bit = config.get("load_in_4bit", config.get("use_qlora", False))
    emit({"type": "info", "message": f"Loading model: {base_model}, load_in_4bit={load_in_4bit}"})

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_config, device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, device_map="auto",
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            trust_remote_code=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    emit({"type": "info", "message": "Model loaded OK, applying LoRA..."})

    # --- LoRA 配置 ---
    lora_r = config.get("lora_r", config.get("lora_rank", 8))
    lora_alpha = config.get("lora_alpha", config.get("lora_scale", 16.0))

    target_modules = config.get("target_modules", "all-linear")
    if target_modules == "all-linear" or not isinstance(target_modules, list):
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total = sum(p.numel() for p in model.parameters()) / 1e6
    emit({"type": "info", "message": f"Trainable: {trainable:.3f}M / {total:.3f}M ({trainable/total*100:.2f}%)"})

    # --- formatting_func ---
    if fmt in ("chat", "style_transfer"):
        def formatting_func(examples):
            msgs_field = examples.get("messages", [])
            if msgs_field and isinstance(msgs_field[0], dict):
                conversations = [msgs_field]
            else:
                conversations = msgs_field
            texts = []
            for msgs in conversations:
                try:
                    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                except Exception:
                    text = "\n".join(
                        f"{m.get('role', '')}: {m.get('content', '')}" for m in msgs if isinstance(m, dict)
                    )
                texts.append(text)
            return texts
        fmt_field = None
    else:
        formatting_func = None
        fmt_field = "text"

    # --- 输出目录 ---
    output_name = _sanitize_name(config.get("output_name", "novel_model"))
    output_dir = base / "data" / "models" / "adapter" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"

    save_steps = min(100, max(10, max_steps // 20))
    log_steps = min(10, max(5, max_steps // 200))

    # --- 进度回调 ---
    start_ts = time.time()

    class EventCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and state.global_step > 0:
                elapsed = time.time() - start_ts
                eta = int((max_steps - state.global_step) * elapsed / max(state.global_step, 1))
                emit({
                    "type": "progress",
                    "step": state.global_step,
                    "total_steps": max_steps,
                    "loss": round(logs.get("loss", 0), 4),
                    "val_loss": round(logs.get("eval_loss", 0), 4),
                    "progress": round(state.global_step / max_steps * 100, 1),
                    "eta_seconds": eta,
                    "tokens_per_sec": 0,
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                })

    # --- 训练参数 ---
    gradient_checkpointing = config.get("gradient_checkpointing", config.get("grad_checkpoint", False))

    training_args = SFTConfig(
        output_dir=str(ckpt_dir),
        max_steps=max_steps,
        max_seq_length=max_seq_length,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        warmup_ratio=config.get("warmup_ratio", 0.03),
        learning_rate=config.get("learning_rate", 2e-4),
        optim="adamw_torch",
        logging_steps=log_steps,
        save_strategy="steps",
        save_steps=save_steps * 10,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=save_steps if val_ds is not None else None,
        load_best_model_at_end=val_ds is not None,
        metric_for_best_model="eval_loss" if val_ds is not None else None,
        greater_is_better=False,
        seed=config.get("seed", 42),
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
        gradient_checkpointing=gradient_checkpointing,
        dataset_text_field=fmt_field,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        formatting_func=formatting_func,
        callbacks=[EventCallback()],
    )

    # --- 开始训练 ---
    resume_path = ckpt_dir if any(ckpt_dir.glob("checkpoint-*")) else None
    if resume_path:
        emit({"type": "info", "message": f"Resuming from checkpoint: {ckpt_dir}"})

    emit({"type": "info", "message": "Starting PyTorch LoRA training..."})
    trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)

    # --- 保存 adapter ---
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    elapsed = int(time.time() - start_ts)
    model_info = {
        "name": output_name,
        "base_model": base_model,
        "backend": "torch",
        "style": data["meta"].get("style_label", ""),
        "dataset": data["dataset_id"],
        "train_sample_count": len(train_data),
        "eval_sample_count": len(val_data),
        "tag_distribution": data["tag_distribution"],
        "max_steps": max_steps,
        "lora_r": lora_r,
        "target_modules": target_modules,
        "elapsed_seconds": elapsed,
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    (output_dir / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    emit({"type": "done", "message": f"Training complete in {elapsed}s", "model_path": str(output_dir)})
