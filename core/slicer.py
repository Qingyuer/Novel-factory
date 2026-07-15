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
    format: "chat" | "completion" | "text" | "style_transfer"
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
                    "tags": [],       # 样本分类标签
                    "eval_only": False,  # 是否仅用于评测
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
                elif format == "style_transfer":
                    # 风格迁移模式：user 放结构稿（占位），assistant 放目标正文
                    # 实际的结构稿由外部工具（如 DeepSeek）生成后通过 import 端点导入
                    data = {
                        "messages": [
                            {"role": "system", "content": f"你是一个擅长{style_label}风格的小说改写专家。根据用户提供的结构大纲，将其扩展为目标风格的正文。克制解释，保持原文的节奏感和留白，不要平均用力。"},
                            {"role": "user", "content": chunk},
                            {"role": "assistant", "content": chunk},
                        ],
                        **meta,
                    }
                else:  # text
                    data = {"text": chunk, **meta}

                samples.append(data)
                sample_id += 1

    return samples


def import_paired_data(
    text: str,
    style_label: str,
    source_name: str = "imported",
) -> List[dict]:
    """
    导入风格迁移配对数据，支持两种格式：

    格式 A — 简化写法（推荐，适合手工或脚本生成）:
    {"user": "低表达结构稿", "assistant": "目标风格正文"}
    可选 "tags": [...] 和 "eval_only": bool

    格式 B — 项目内部格式（和现有数据集一致）:
    {"messages": [{"role":"system",...},{"role":"user",...},{"role":"assistant",...}], "id":..., "source":..., ...}
    """
    import json as _json
    samples = []
    sample_id = 0

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = _json.loads(line)
        except _json.JSONDecodeError:
            continue

        # 格式 B：已经是项目内部格式（有 messages 字段）
        if "messages" in row and isinstance(row["messages"], list):
            samples.append(row)
            sample_id += 1
            continue

        # 格式 A：简化写法
        user_content = row.get("user") or row.get("prompt") or ""
        assistant_content = row.get("assistant") or row.get("completion") or row.get("output") or ""
        if not user_content or not assistant_content:
            continue

        h = hashlib.sha256(assistant_content.encode()).hexdigest()

        meta = {
            "id": f"s{sample_id:06d}",
            "source": source_name,
            "chapter": "",
            "offset": 0,
            "token_count": len(assistant_content),
            "hash": h[:16],
            "excluded": False,
            "tags": row.get("tags", []),
            "eval_only": row.get("eval_only", False),
        }

        data = {
            "messages": [
                {"role": "system", "content": f"你是一个擅长{style_label}风格的小说改写专家。根据用户提供的结构大纲，将其扩展为目标风格的正文。克制解释，保持原文的节奏感和留白，不要平均用力。"},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
            **meta,
        }
        samples.append(data)
        sample_id += 1

    return samples
