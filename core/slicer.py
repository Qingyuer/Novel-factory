"""
core/slicer.py — txt 预处理 + 切片 → jsonl 格式
"""
import hashlib
import json
import re
from pathlib import Path
from typing import List

try:
    import chardet
except ImportError:
    chardet = None


# 广告/版权行正则
_AD_PATTERNS = re.compile(
    r"(本章完|笔趣阁|请记住本书|作者有话说|版权所有|www\.|http|最新章节|手机阅读|全文免费)"
)

# 章节标题正则
_CHAPTER_PATTERN = re.compile(r"^第[零一二三四五六七八九十百千\d]{1,6}[章节回]")


def _detect_and_read(path: Path) -> str:
    raw = path.read_bytes()
    if chardet:
        detected = chardet.detect(raw)
        encoding = detected.get("encoding") or "utf-8"
    else:
        encoding = "utf-8"
    try:
        return raw.decode(encoding, errors="replace")
    except Exception:
        return raw.decode("utf-8", errors="replace")


def _clean_text(text: str) -> str:
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if _AD_PATTERNS.search(line):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _split_by_chapters(text: str) -> List[tuple]:
    """按章节边界切分，返回 (chapter_title, content) 列表"""
    lines = text.splitlines()
    chapters = []
    current_title = "序章"
    current_lines = []
    for line in lines:
        if _CHAPTER_PATTERN.match(line):
            if current_lines:
                chapters.append((current_title, "\n".join(current_lines)))
            current_title = line.strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        chapters.append((current_title, "\n".join(current_lines)))
    return chapters


def _sliding_window(text: str, chunk_size: int, overlap: int) -> List[tuple]:
    """对长文本做滑动窗口二次切分，返回 (offset, chunk) 列表"""
    chunks = []
    step = chunk_size - overlap
    if step <= 0:
        step = chunk_size
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if len(chunk) >= 500:
            chunks.append((start, chunk))
        start += step
    return chunks


def slice_novels(
    novel_paths: List[Path],
    style_label: str,
    chunk_size: int = 2000,
    overlap: int = 200,
    format: str = "chat",
    system_prompt: str = "你是一个写{style}小说的专业作家",
) -> List[dict]:
    """
    切片入口函数
    format: "chat" | "completion" | "text"
    """
    system_prompt = system_prompt.replace("{style}", style_label)
    seen_hashes = set()
    samples = []
    sample_id = 0

    for novel_path in novel_paths:
        text = _detect_and_read(novel_path)
        text = _clean_text(text)
        chapters = _split_by_chapters(text)

        for chapter_title, chapter_content in chapters:
            if len(chapter_content) <= chunk_size:
                chunks = [(0, chapter_content)]
            else:
                chunks = _sliding_window(chapter_content, chunk_size, overlap)

            for offset, chunk in chunks:
                if len(chunk) < 500:
                    continue
                h = hashlib.sha256(chunk.encode()).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                meta = {
                    "id": f"s{sample_id:06d}",
                    "source": novel_path.name,
                    "chapter": chapter_title,
                    "offset": offset,
                    "token_count": len(chunk),
                    "hash": h[:16],
                    "excluded": False,
                }

                if format == "chat":
                    data = {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"请用{style_label}的风格，继续写一段精彩的故事"},
                            {"role": "assistant", "content": chunk},
                        ],
                        **meta,
                    }
                elif format == "completion":
                    half = len(chunk) // 2
                    data = {
                        "prompt": chunk[:half],
                        "completion": chunk[half:],
                        **meta,
                    }
                else:  # text
                    data = {"text": chunk, **meta}

                samples.append(data)
                sample_id += 1

    return samples
