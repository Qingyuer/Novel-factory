"""
routes/training.py — 训练控制（run_id 架构 + 可靠 WebSocket 推流）
"""
import asyncio
import json
import multiprocessing
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "data" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# 全局记录当前运行的子进程（仅在单进程单 worker 下有效）
_active_processes: dict[str, multiprocessing.Process] = {}


class TrainingConfig(BaseModel):
    backend: str = "mlx"
    dataset_id: str
    base_model: str = "Qwen/Qwen3.5-4B"
    output_name: str
    use_qlora: bool = False
    lora_rank: int = 8
    lora_scale: float = 20.0
    num_layers: int = 16
    iters: int = -1
    token_budget: int = 10_000_000
    warmup_ratio: float = 0.03
    seed: int = 42
    val_split: float = 0.0
    batch_size: int = 4
    learning_rate: float = 1e-5
    max_seq_length: int = 2048
    grad_accumulation_steps: int = 1
    grad_checkpoint: bool = False
    target_modules: str = "all-linear"


def _run_in_process(config: dict, run_id: str, base_dir: str):
    from core.trainer import run_training
    run_training(config, run_id, base_dir)


@router.post("/start")
def start_training(config: TrainingConfig):
    run_id = uuid.uuid4().hex[:8]
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_dict = config.model_dump()
    config_dict["_run_id"] = run_id
    (run_dir / "config.json").write_text(
        json.dumps(config_dict, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 写初始状态（方便 status 接口在子进程启动前也有响应）
    with open(run_dir / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": int(time.time()), "type": "queued", "message": "Training queued"}) + "\n")

    p = multiprocessing.Process(
        target=_run_in_process,
        args=(config_dict, run_id, str(BASE_DIR)),
        daemon=False,
    )
    p.start()
    _active_processes[run_id] = p
    return {"run_id": run_id, "status": "started"}


@router.post("/{run_id}/stop")
def stop_training(run_id: str):
    events_path = RUNS_DIR / run_id / "events.jsonl"
    if not events_path.exists():
        raise HTTPException(404, "Run not found")

    proc = _active_processes.get(run_id)
    if proc:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        del _active_processes[run_id]

    # 不论进程是否在内存中，都写 stopped 事件（服务重启后进程丢失也能正常停止）
    with open(events_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": int(time.time()), "type": "stopped", "message": "Stopped by user"}) + "\n")
    return {"run_id": run_id, "status": "stopped"}


@router.get("/{run_id}/status")
def get_status(run_id: str):
    events_path = RUNS_DIR / run_id / "events.jsonl"
    if not events_path.exists():
        raise HTTPException(404, "Run not found")

    events = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    if not events:
        return {"run_id": run_id, "status": "idle"}

    last = events[-1]
    proc = _active_processes.get(run_id)
    is_alive = proc.is_alive() if proc else False

    status = "running" if is_alive else (
        "done" if last.get("type") == "done" else
        "error" if last.get("type") == "error" else
        "stopped" if last.get("type") == "stopped" else "unknown"
    )

    progress_events = [e for e in events if e.get("type") == "progress"]
    latest = progress_events[-1] if progress_events else {}

    return {
        "run_id": run_id,
        "status": status,
        "step": latest.get("step", 0),
        "total_steps": latest.get("total_steps", 0),
        "progress": latest.get("progress", 0),
        "loss": latest.get("loss"),
        "val_loss": latest.get("val_loss"),
        "eta_seconds": latest.get("eta_seconds"),
    }


@router.get("/history")
def training_history():
    result = []
    def _run_mtime(d):
        ep = d / "events.jsonl"
        return ep.stat().st_mtime if ep.exists() else 0

    for run_dir in sorted(RUNS_DIR.iterdir(), key=_run_mtime, reverse=True):
        if not run_dir.is_dir():
            continue
        config_path = run_dir / "config.json"
        events_path = run_dir / "events.jsonl"
        config = {}
        if config_path.exists():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        last_event = {}
        if events_path.exists():
            lines = [l.strip() for l in events_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines:
                try:
                    last_event = json.loads(lines[-1])
                except Exception:
                    pass
        result.append({
            "run_id": run_dir.name,
            "dataset_id": config.get("dataset_id"),
            "output_name": config.get("output_name"),
            "base_model": config.get("base_model"),
            "last_event_type": last_event.get("type", "unknown"),
        })
    return result


async def _tail_events(events_path: Path, ws: WebSocket):
    """[P2 Fix] 用 seek/readline 可靠追尾，避免半写入 json.loads 崩溃"""
    pos = 0
    while True:
        if events_path.exists():
            with events_path.open("r", encoding="utf-8") as f:
                f.seek(pos)
                while True:
                    line = f.readline()
                    # 只处理完整行（以 \n 结尾）
                    if not line or not line.endswith("\n"):
                        break
                    pos = f.tell()
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    await ws.send_json(event)
                    if event.get("type") in ("done", "error", "stopped"):
                        return
        await asyncio.sleep(0.5)


@router.get("/backends")
def list_backends():
    backends = []
    try:
        import mlx_lm
        backends.append({"id": "mlx", "name": "MLX (Apple Silicon)", "available": True})
    except ImportError:
        backends.append({"id": "mlx", "name": "MLX (Apple Silicon)", "available": False})
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        backends.append({
            "id": "torch",
            "name": f"PyTorch CUDA ({gpu_name})" if cuda_ok else "PyTorch CUDA (no GPU)",
            "available": cuda_ok,
        })
    except ImportError:
        backends.append({"id": "torch", "name": "PyTorch CUDA", "available": False})
    return {"backends": backends}


@router.websocket("/ws/{run_id}")
async def ws_training(websocket: WebSocket, run_id: str):
    await websocket.accept()
    events_path = RUNS_DIR / run_id / "events.jsonl"
    try:
        await _tail_events(events_path, websocket)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
