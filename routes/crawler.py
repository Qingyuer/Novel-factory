"""
routes/crawler.py — 数据采集路由

GET  /api/crawler/categories         — 可选类型列表
POST /api/crawler/fanqie/search      — 从番茄完结榜抓取书单
POST /api/crawler/queue              — 添加下载任务
DELETE /api/crawler/tasks/{task_id}  — 取消/删除任务
GET  /api/crawler/tasks              — 查询所有任务
GET  /api/crawler/stats              — 统计数据
WS   /api/crawler/ws                 — 实时进度推送
"""
import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from core.crawler import FANQIE_CATEGORIES, FanqieCrawler, TaskManager, LogBuffer

router = APIRouter()
logger = logging.getLogger(__name__)


# ─── Schemas ─────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    category: str = "都市"
    limit: int = 30


class QueueRequest(BaseModel):
    title: str
    category: Optional[str] = "未分类"


# ─── 接口 ──────────────────────────────────────────────────────────────────────
@router.get("/categories")
def get_categories():
    """返回可爬取的类型列表"""
    return {"categories": list(FANQIE_CATEGORIES.keys())}


@router.post("/fanqie/search")
async def fanqie_search(req: SearchRequest):
    """从番茄完结榜抓取书单"""
    if req.category not in FANQIE_CATEGORIES:
        raise HTTPException(400, f"不支持的类型：{req.category}")
    if not (1 <= req.limit <= 100):
        raise HTTPException(400, "limit 须在 1-100 之间")

    crawler = FanqieCrawler()
    try:
        books = await crawler.fetch(req.category, req.limit)
    except Exception as e:
        logger.error(f"Fanqie search error: {e}")
        raise HTTPException(502, f"番茄爬取失败：{e}")

    # 标记已在队列/已完成的书
    tm = TaskManager.get()
    task_titles = {t["title"]: t["status"] for t in tm.get_tasks()}
    for book in books:
        book["queue_status"] = task_titles.get(book["title"], None)

    return {"count": len(books), "books": books}


@router.post("/queue")
def add_to_queue(req: QueueRequest):
    """手动加入下载队列"""
    title = req.title.strip()
    if not title:
        raise HTTPException(400, "书名不能为空")

    tm = TaskManager.get()
    task = tm.add_task(title, req.category or "未分类")
    return task


@router.get("/tasks")
def list_tasks():
    """查询所有任务"""
    tm = TaskManager.get()
    return tm.get_tasks()


@router.delete("/tasks/{task_id}")
def delete_or_cancel_task(task_id: str):
    """取消（进行中）或删除（已完成/失败）任务"""
    tm = TaskManager.get()

    # 先尝试取消
    if tm.cancel_task(task_id):
        return {"action": "cancelled", "task_id": task_id}

    # 再尝试删除
    if tm.delete_task(task_id):
        return {"action": "deleted", "task_id": task_id}

    raise HTTPException(404, "任务不存在")


@router.get("/stats")
def get_stats():
    """统计面板数据"""
    return TaskManager.get().get_stats()


@router.get("/logs")
def get_logs(since: int = 0):
    """获取日志（since=已有条数，用于增量拉取）"""
    logs = LogBuffer.get(since)
    return {"total": LogBuffer.count(), "logs": logs}


# ─── WebSocket ─────────────────────────────────────────────────────────────────
@router.websocket("/ws")
async def crawler_ws(websocket: WebSocket):
    """实时推送任务状态 + 日志（合并帧）"""
    await websocket.accept()
    tm = TaskManager.get()

    def make_frame():
        return json.dumps({
            "tasks": tm.get_tasks(),
            "logs":  LogBuffer.all(),
        }, ensure_ascii=False)

    # 连接时先发全量
    try:
        await websocket.send_text(make_frame())
    except Exception:
        return

    async def on_update(tasks: list[dict]):
        try:
            await websocket.send_text(make_frame())
        except Exception:
            pass

    tm.register_ws(on_update)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        tm.unregister_ws(on_update)

