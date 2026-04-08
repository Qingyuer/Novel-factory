"""
core/trainer.py — Unsloth LoRA 训练封装（子进程执行）
"""
import torch
import json
import math
import re
import time
from pathlib import Path


def _sanitize_name(name: str) -> str:
    """[P1 Fix] 防止路径穿越和 Windows 非法字符"""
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
        import torch
        _do_training(config, base, emit)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        emit({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": tb})


def _do_training(config: dict, base: Path, emit):
    """实际训练逻辑；所有未捕获异常由 run_training 记录"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer, SFTConfig
        from datasets import Dataset
    except ImportError as e:
        emit({"type": "error", "message": f"Import error: {e}"})
        return

    dataset_id = config["dataset_id"]
    dataset_path = base / "data" / "datasets" / f"{dataset_id}.jsonl"
    meta_path    = base / "data" / "datasets" / f"{dataset_id}_meta.json"

    if not dataset_path.exists():
        emit({"type": "error", "message": f"Dataset not found: {dataset_id}"})
        return

    meta          = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    excluded_ids  = set(meta.get("excluded_ids", []))
    fmt           = meta.get("format", "chat")

    raw_samples = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        s = json.loads(line)
        if s.get("id") in excluded_ids:
            continue
        raw_samples.append(s)

    emit({"type": "info", "message": f"Loaded {len(raw_samples)} samples (excluded {len(excluded_ids)})"})

    if not raw_samples:
        emit({"type": "error", "message": "No training samples after exclusion"})
        return

    # 计算 max_steps
    max_seq_length = config.get("max_seq_length", 4096)
    batch_size     = config.get("per_device_train_batch_size", 1)  # M系列默认批次大小1
    max_steps      = config.get("max_steps", -1)
    if max_steps <= 0:
        token_budget  = config.get("token_budget", 50_000_000)
        total_tokens  = sum(min(s.get("token_count", max_seq_length), max_seq_length) for s in raw_samples)
        epochs        = math.ceil(token_budget / max(total_tokens, 1))
        max_steps     = math.ceil(len(raw_samples) / batch_size) * max(1, epochs)
        emit({"type": "info", "message": f"Auto max_steps={max_steps}"})

    # 准备 HF Dataset
    if fmt == "chat":
        hf_dataset = Dataset.from_list([{"messages": s["messages"]} for s in raw_samples])
    elif fmt == "completion":
        hf_dataset = Dataset.from_list([{"text": s["prompt"] + s["completion"]} for s in raw_samples])
    else:
        hf_dataset = Dataset.from_list([{"text": s["text"]} for s in raw_samples])

    val_split = config.get("val_split", 0.05)
    if len(raw_samples) >= 10 and 0 < val_split < 1:
        split = hf_dataset.train_test_split(test_size=val_split, seed=config.get("seed", 42))
        train_ds, val_ds = split["train"], split["test"]
    else:
        train_ds, val_ds = hf_dataset, None
        emit({"type": "info", "message": "Dataset too small for val split, skipping eval"})

    emit({"type": "info", "message": f"Train={len(train_ds)}, Val={len(val_ds) if val_ds else 0}"})

    # 加载模型
    base_model = config.get("base_model", "Qwen/Qwen2.5-3B-Instruct")
    load_in_4bit = config.get("load_in_4bit", True)
    emit({"type": "info", "message": f"Loading model: {base_model}, load_in_4bit={load_in_4bit}"})

    model_kwargs = {
        "device_map": "mps",
        "torch_dtype": torch.float16,  # MPS用float16速度提升一倍
        "trust_remote_code": True,
    }

    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            model_kwargs["quantization_config"] = bnb_config
            emit({"type": "info", "message": "Enabled 4-bit quantization for MPS"})
        except ImportError:
            emit({"type": "warning", "message": "bitsandbytes not installed, falling back to full precision"})

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        **model_kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    emit({"type": "info", "message": "Model loaded OK, applying LoRA..."})

    if "qwen" in base_model.lower():
        tokenizer.eos_token = "<|im_end|>"
        tokenizer.pad_token = tokenizer.eos_token

    # "all-linear" 字符串会被新版 peft 逐字符拆分，改成显式列表
    target_modules_cfg = config.get("target_modules", "all-linear")
    if target_modules_cfg == "all-linear" or not isinstance(target_modules_cfg, list):
        target_modules_cfg = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    # LoRA配置
    lora_config = LoraConfig(
        r                          = config.get("lora_r", 16),
        lora_alpha                 = config.get("lora_alpha", 16),
        target_modules             = target_modules_cfg,
        lora_dropout               = 0,
        bias                       = "none",
        task_type                  = "CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    # MPS编译加速，提速20-30%
    import torch
    model = torch.compile(model, backend="aot_eager")
    emit({"type": "info", "message": "LoRA applied, preparing trainer..."})

    output_name = _sanitize_name(config.get("output_name", "novel_model"))
    output_dir  = base / "data" / "models" / "adapter" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir    = output_dir / "checkpoints"
    save_steps    = min(100, max(10, max_steps // 20))
    log_steps     = min(10, max(5, max_steps // 200))   # 比 save 更频繁，让 UI 快速看到进度

    from transformers import TrainerCallback
    start_ts = time.time()

    # chat 格式需要 formatting_func 把 messages 列表转成文本
    if fmt == "chat":
        def formatting_func(examples):
            msgs_field = examples.get("messages", [])
            # 检测是单样本还是批量：单样本时 msgs_field 是 [dict, dict, ...]
            #                       批量时是 [[dict,...], [dict,...], ...]
            if msgs_field and isinstance(msgs_field[0], dict):
                conversations = [msgs_field]          # 包成列表统一处理
            else:
                conversations = msgs_field

            texts = []
            for msgs in conversations:
                try:
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    )
                except Exception:
                    text = "\n".join(
                        f"{m.get('role','')}: {m.get('content','')}"
                        for m in msgs if isinstance(m, dict)
                    )
                texts.append(text)
            # unsloth 要求始终返回 list，即使单样本也要包成 list
            return texts
        fmt_field = None
    else:
        formatting_func = None
        fmt_field = "text"

    class EventCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and state.global_step > 0:
                elapsed = time.time() - start_ts
                eta     = int((max_steps - state.global_step) * elapsed / max(state.global_step, 1))
                emit({
                    "type"       : "progress",
                    "step"       : state.global_step,
                    "total_steps": max_steps,
                    "loss"       : round(logs.get("loss", 0), 4),
                    "val_loss"   : round(logs.get("eval_loss", 0), 4),
                    "progress"   : round(state.global_step / max_steps * 100, 1),
                    "eta_seconds": eta,
                })

    training_args = SFTConfig(
        output_dir                 = str(ckpt_dir),
        max_steps                  = max_steps,
        max_length                 = max_seq_length,
        per_device_train_batch_size= batch_size,
        gradient_accumulation_steps= config.get("gradient_accumulation_steps", 4),
        warmup_ratio               = config.get("warmup_ratio", 0.03),
        learning_rate              = config.get("learning_rate", 3e-4),
        optim                      = "adamw_torch",  # 兼容MPS的优化器
        logging_steps              = log_steps,
        save_strategy              = "steps",
        save_steps                 = save_steps * 10,  # 大幅减少 checkpoint 保存频率，只在训练快结束时保存
        eval_strategy              = "steps" if val_ds is not None else "no",
        eval_steps                 = save_steps if val_ds is not None else None,
        load_best_model_at_end     = val_ds is not None,
        metric_for_best_model      = "eval_loss" if val_ds is not None else None,
        greater_is_better          = False,
        seed                       = config.get("seed", 42),
        fp16                       = True,
        bf16                       = False,
        report_to                  = "none",
        dataset_text_field         = fmt_field,
    )

    trainer = SFTTrainer(
        model            = model,
        args             = training_args,
        train_dataset    = train_ds,
        eval_dataset     = val_ds,
        processing_class = tokenizer,
        formatting_func  = formatting_func,
        callbacks        = [EventCallback()],
    )

    resume_path = ckpt_dir if any(ckpt_dir.glob("checkpoint-*")) else None
    if resume_path:
        emit({"type": "info", "message": f"Resuming from checkpoint: {ckpt_dir}"})
    emit({"type": "info", "message": "Starting trainer.train()..."})
    trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    elapsed    = int(time.time() - start_ts)
    model_info = {
        "name"            : output_name,
        "base_model"      : base_model,
        "style"           : meta.get("style_label", ""),
        "dataset"         : dataset_id,
        "steps"           : max_steps,
        "elapsed_seconds" : elapsed,
        "created_at"      : time.strftime("%Y-%m-%d %H:%M"),
    }
    (output_dir / "model_info.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    emit({"type": "done", "message": f"Training complete in {elapsed}s", "model_path": str(output_dir)})
