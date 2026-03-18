"""
routes/novels.py — 小说原始文件管理
"""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
NOVELS_DIR = BASE_DIR / "data" / "novels"


def _sanitize_filename(raw: str) -> str:
    """[P1 Fix] 防止路径穿越 + Windows 非法字符"""
    name = Path(raw or "").name  # 去掉目录部分
    if not name or Path(name).suffix.lower() != ".txt":
        raise HTTPException(400, "Only .txt files are allowed")
    illegal = set('<>:"/\\|?*')
    if any(c in name for c in illegal):
        raise HTTPException(400, f"Filename contains illegal characters")
    return name


def _novel_id(name: str) -> str:
    return hashlib.md5(name.encode()).hexdigest()[:12]


def _list_novels():
    result = []
    for f in sorted(NOVELS_DIR.glob("*.txt"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = f.stat()
        result.append({
            "id": _novel_id(f.name),
            "name": f.name,
            "size": stat.st_size,
            "upload_time": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return result


@router.post("/upload")
async def upload_novels(files: list[UploadFile] = File(...)):
    uploaded = []
    for file in files:
        filename = _sanitize_filename(file.filename)
        save_path = (NOVELS_DIR / filename).resolve()
        # [P1 Fix] 二次校验路径在允许目录内
        if NOVELS_DIR.resolve() not in save_path.parents and save_path != NOVELS_DIR.resolve() / filename:
            raise HTTPException(400, "Invalid path")
        # [P2 Fix] 流式写入，避免大文件一次性进内存
        with save_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        size = save_path.stat().st_size
        uploaded.append({"id": _novel_id(filename), "name": filename, "size": size})
    return {"uploaded": uploaded}


@router.get("")
def list_novels():
    return _list_novels()


@router.delete("/{novel_id}")
def delete_novel(novel_id: str):
    for f in NOVELS_DIR.glob("*.txt"):
        if _novel_id(f.name) == novel_id:
            f.unlink()
            return {"deleted": novel_id}
    raise HTTPException(status_code=404, detail="Novel not found")
