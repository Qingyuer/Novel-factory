"""
Novel Trainer — FastAPI 主入口
"""
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from routes import novels, datasets, training, models, crawler
from core.crawler import TaskManager

# [P3 Fix] 使用绝对路径，避免 cwd 漂移
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

for d in ["novels", "datasets", "runs",
          "models/adapter", "models/merged", "models/gguf"]:
    (DATA_DIR / d).mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时初始化 TaskManager 并运行后台 worker"""
    tm = TaskManager.get()
    await tm.start_worker()
    yield
    # 关闭时 worker 会随 event loop 结束


app = FastAPI(title="Novel Trainer", version="1.0.0", lifespan=lifespan)

# [P2 Fix] 本地工具不需要 allow_credentials=True + allow_origins=["*"] 组合
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(novels.router,   prefix="/api/novels",   tags=["novels"])
app.include_router(datasets.router, prefix="/api/datasets", tags=["datasets"])
app.include_router(training.router, prefix="/api/training", tags=["training"])
app.include_router(models.router,   prefix="/api/models",   tags=["models"])
app.include_router(crawler.router,  prefix="/api/crawler",  tags=["crawler"])

app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

if __name__ == "__main__":
    # [P2 Fix] 绑定 127.0.0.1，不暴露到局域网
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
