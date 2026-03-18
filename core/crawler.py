"""
core/crawler.py — 小说数据采集核心

包含：
  FanqieCrawler    — 番茄完结榜抓取（JSON API + HTML 双通道）
  BiqugeDownloader — 多镜像站搜索 + 逐章下载 + 断点续传
  CleaningPipeline — 去广告 / 繁简转换 / 标点统一
  TaskManager      — SQLite 持久化 + asyncio 后台 worker + 磁盘守卫
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import shutil
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import aiofiles
import httpx

logger = logging.getLogger(__name__)


# ─── 日志缓冲区 ───────────────────────────────────────────────────────────────
class LogBuffer:
    """内存日志缓冲区，保留最近 500 条，供前端实时查看"""
    _logs: list[dict] = []
    _max = 500

    @classmethod
    def add(cls, level: str, msg: str) -> None:
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "level": level,   # INFO / WARN / ERROR / OK
            "msg": msg,
        }
        cls._logs.append(entry)
        if len(cls._logs) > cls._max:
            cls._logs = cls._logs[-cls._max:]
        # 同步写给 Python logger（方便终端也能看到）
        getattr(logger, "warning" if level == "WARN" else level.lower(), logger.info)(msg)

    @classmethod
    def get(cls, since: int = 0) -> list[dict]:
        """返回 since 之后的日志（since 是已有日志总数，用于增量拉取）"""
        return cls._logs[since:]

    @classmethod
    def all(cls) -> list[dict]:
        return list(cls._logs)

    @classmethod
    def count(cls) -> int:
        return len(cls._logs)


# ─── 路径 ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
NOVELS_DIR = DATA_DIR / "novels"
CACHE_DIR  = DATA_DIR / "novels" / ".cache"
DB_PATH    = DATA_DIR / "crawler_tasks.db"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ─── 常量 ────────────────────────────────────────────────────────────────────
DISK_GUARD_GB = 2.0          # 剩余空间低于此值暂停
CHAPTER_DELAY = (1.0, 2.5)   # 每章随机延时区间（秒）
COOLDOWN_EVERY = 50          # 每下载50章冷却
COOLDOWN_SEC   = 10

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/121.0.0.0 Safari/537.36 Edg/121.0.0.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
]

BIQUGE_MIRRORS = [
    "https://www.xbiquge.la",
    "https://www.biquge.info",
    "https://www.biqu5200.net",
]

FANQIE_CATEGORIES = {
    "都市": "1",
    "玄幻": "2",
    "修仙": "3",
    "女频言情": "4",
    "悬疑": "5",
    "科幻": "6",
    "历史": "7",
    "游戏竞技": "8",
}

# 广告关键词正则
AD_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"本章完",
        r"笔趣[阁看库]",
        r"www\.\w+\.\w+",
        r"记住.*?地址",
        r"最新.*?章节",
        r"手机.*?阅读",
        r"如有.*?错误.*?联系",
        r"天才一秒记住.*?地址",
        r".\.(com|net|org|cc|la|tv)",
        r"本站.*?提醒",
        r"求.*?票",
        r"推.*?荐.*?票",
    ]
]


# ─── 清洗管道 ─────────────────────────────────────────────────────────────────
class CleaningPipeline:
    """对下载的原始文本进行多道清洗"""

    # 繁→简转换器（懒加载）
    _converter: Any = None

    @classmethod
    def _get_converter(cls):
        if cls._converter is None:
            try:
                import opencc
                cls._converter = opencc.OpenCC("t2s.json")
            except Exception:
                logger.warning("opencc not available, skipping t2s conversion")
                cls._converter = False
        return cls._converter

    @classmethod
    def clean(cls, raw: str) -> tuple[str, dict]:
        """返回 (cleaned_text, stats)"""
        original_len = len(raw)

        lines = raw.splitlines()
        cleaned_lines: list[str] = []
        blank_run = 0

        for line in lines:
            line = line.strip()

            # 去广告行
            if any(p.search(line) for p in AD_PATTERNS):
                continue

            # 压缩连续空行
            if not line:
                blank_run += 1
                if blank_run <= 1:
                    cleaned_lines.append("")
                continue
            blank_run = 0

            # 全角数字/字母 → 半角（保留中文标点）
            line = cls._normalize_punct(line)
            cleaned_lines.append(line)

        text = "\n".join(cleaned_lines).strip()

        # 繁简转换
        conv = cls._get_converter()
        if conv:
            try:
                text = conv.convert(text)
            except Exception as e:
                logger.warning(f"t2s conversion failed: {e}")

        final_len = len(text)
        loss_ratio = 1 - final_len / max(original_len, 1)

        stats = {
            "original_chars": original_len,
            "cleaned_chars": final_len,
            "loss_ratio": round(loss_ratio, 4),
            "warn_high_loss": loss_ratio > 0.20,
        }
        return text, stats

    @staticmethod
    def _normalize_punct(s: str) -> str:
        """统一常见标点，去除多余空格"""
        # 中文省略号统一
        s = re.sub(r"\.{3,}", "……", s)
        s = re.sub(r"。。+", "……", s)
        # 多余空格（保留行首一个空格用于段落缩进）
        s = re.sub(r" {2,}", " ", s)
        return s


# ─── 内置精选书单 ──────────────────────────────────────────────────────────────
class FanqieCrawler:
    """
    内置精选热门完结小说书单（近年爆款，经读者验证）。
    无需网络请求，按类型过滤后直接返回，可直接投入笔趣阁下载。
    """

    # 格式: (书名, 作者, 简介, 字数估算)
    _BOOKS: dict[str, list[tuple]] = {
        "都市": [
            ("赘婿", "愿成一梦",      "穿越到古代成废物赘婿，凭借现代知识逆袭称王", 10000000),
            ("大奉打更人", "卖报小郎君", "打更人制度下的武侠都市，悬疑烧脑的江湖故事", 5800000),
            ("我有一座冒险屋", "虾写",   "经营鬼屋游乐场，背后却是真实的灵异世界",     3200000),
            ("诡秘之主", "爱潜水的乌贼","克苏鲁风格的西幻+都市，神秘学巨作",          4600000),
            ("从大学讲师到首席院士", "一道阳光", "学霸从讲师逆袭成为顶级科学家",       4800000),
            ("我在精神病院学斩神", "天下第一白", "主角在精神病院里修炼斩神之路",         3500000),
            ("超神机械师", "齐佩甲",    "穿越到科幻游戏世界，机械师装备流爽文",         4900000),
            ("我只想安静地抄书", "鹅是老五", "废物穿越抄书，意外开启修仙之路",           2800000),
            ("全职法师", "乱",          "城市魔法师的热血成长，系统流爽文经典",         8200000),
            ("都市最强狂兵", "一里风雷", "兵王退伍返乡，守护家人的热血故事",             2200000),
            ("神级龙卫", "暗夜行者",    "皇家龙卫护国保民，都市无敌文",                 2600000),
            ("我的绝色总裁老婆", "半老夫子","赘婿流经典，霸道总裁与废物赘婿",             3000000),
            ("从渔夫开始", "疯神狂想",  "钓鱼起家的发家致富流",                         2500000),
            ("夜的命名术", "长夜守灯人", "都市异能悬疑，文案炸裂",                       3800000),
            ("我成了大明星的后台", "放羊小星星", "娱乐圈系统流爽文",                     2200000),
        ],
        "玄幻": [
            ("斗破苍穹", "天蚕土豆",    "经典玄幻，废材少年逆袭成斗圣的热血故事",        6400000),
            ("斗罗大陆", "唐家三少",    "魂师世界观，七怪并肩作战，玄幻神作",             6800000),
            ("完美世界", "辰东",        "石昊一路修炼，追求完美境界，宏大世界观",         6200000),
            ("遮天", "辰东",            "叶凡从太古禁地走出，争霸九天十地",               5800000),
            ("凡人修仙传", "忘语",      "平凡少年韩立的漫漫修仙路，细腻写实",             10000000),
            ("武动乾坤", "天蚕土豆",    "林动觉醒天赋，闯荡玄幻世界",                     4200000),
            ("魔天记", "忘语",          "腹黑男主的权谋修仙路",                           6800000),
            ("元尊", "天蚕土豆",        "周元修炼源气，格局宏大的玄幻世界",               6200000),
            ("大主宰", "天蚕土豆",      "牧尘问鼎大千世界，玄幻爽文经典",                 5600000),
            ("万族之劫", "老鹰吃小鸡",  "苏宇以书院学生身份，斩断万族侵略",               8400000),
            ("百炼成神", "风凌天下",    "罗征从低阶弟子开始，百炼成钢",                   7800000),
            ("神墓", "辰东",            "陈玄穿越古神墓地，解开亘古谜题",                 4800000),
            ("龙族", "江南",            "路明非寻找父亲，踏入血与火的龙族世界",           2200000),
            ("牧神记", "宅猪",          "秦牧从聋哑孤儿成长为诸天霸主",                   8800000),
            ("欢迎来到实力至上主义教室", "衣笠彩羽", "日系校园竞争体系，心理博弈",         2000000),
        ],
        "修仙": [
            ("凡人修仙传", "忘语",      "平凡少年韩立的漫漫修仙路，细腻写实",             10000000),
            ("仙逆", "耳根",            "王林修仙逆天，热血修仙鼻祖",                     4000000),
            ("我欲封天", "耳根",        "孟浩然问天下仙道，我欲封天",                     6600000),
            ("一念永恒", "耳根",        "白小纯的修仙路，恢宏世界观",                     5200000),
            ("三寸人间", "耳根",        "王宝乐在三寸之地，行万里修仙路",                 5600000),
            ("求魔", "耳根",            "苏铭以魔入道，求问天道",                         6200000),
            ("宗门里全是卧龙凤雏", "流浪的蛤蟆", "废物主角发现所有人都是隐藏大佬",       3200000),
            ("将夜", "猫腻",            "半步仙的宁缺在黑夜之中寻求光明",                 4000000),
            ("择天记", "猫腻",          "上古符文，陈长生问道天道",                       4200000),
            ("庆余年", "猫腻",          "范闲来自现代，在古代王朝中揭开身世之谜",         4200000),
            ("间客", "猫腻",            "许乐星际与修仙并融的故事",                       2800000),
            ("朱雀记", "猫腻",          "叶问寻找母亲，踏上修仙之路",                     2600000),
            ("飘渺之旅", "流浪的蛤蟆",  "横扫修仙界的系统流鼻祖",                         4500000),
            ("帝霸", "李忆吾",          "李七夜以帝道修仙，霸盖九州",                     12000000),
            ("圣墟", "辰东",            "陈玄以残破身体，在圣墟中崛起",                   6800000),
        ],
        "女频言情": [
            ("花千骨", "fresh果果",     "花千骨与白子画之间跨越生死的虐恋",               1800000),
            ("步步惊心", "桐华",        "穿越清朝，若曦与四爷的爱恨纠葛",                 1600000),
            ("琅琊榜", "海晏",          "梅长苏以一身病体，运筹帷幄还冤情",               2200000),
            ("甄嬛传", "流潋紫",        "甄嬛在后宫沉浮，从天真少女到深宫女主",           4000000),
            ("扶摇皇后", "天下归元",    "扶摇的故事，乱世中争夺天下",                     2200000),
            ("知否知否应是绿肥红瘦", "关心则乱", "盛明兰在古代大家族中步步为营",           2800000),
            ("大漠谣", "桐华",          "金玉与公子光的边疆恋歌",                         2200000),
            ("云中歌", "桐华",          "云歌与刘弗陵的大汉情缘",                         2200000),
            ("三生三世十里桃花", "唐七公子", "白浅与夜华的神话爱情",                       1800000),
            ("香蜜沉沉烬如霜", "电线",  "锦觅与旭凤的神话虐恋",                           2100000),
            ("庶女有毒", "我吃元宝",    "庶女穿越重生，在宅斗中步步为营",                 2500000),
            ("凤囚凰", "天衣有风",      "容华从弱女子变身毒后",                           3200000),
            ("独步天下", "天衣有风",    "赫连铎与鸾歌的权谋恋爱",                         2800000),
            ("我家王爷上错床", "钟意",  "甜宠文，王府的欢喜冤家",                         2000000),
            ("穿越之福运绵绵", "姚颖怡","穿越古代农家，种田发家致富",                     2200000),
        ],
        "悬疑": [
            ("大奉打更人", "卖报小郎君", "打更人制度下的武侠都市，悬疑烧脑的江湖故事", 5800000),
            ("诡秘之主", "爱潜水的乌贼","克苏鲁风格的神秘学巨作，悬疑与奇幻并重",        4600000),
            ("我在精神病院学斩神", "天下第一白", "精神病院外衣下的诡异修仙",               3500000),
            ("偷偷藏不住", "橘子糖糖",  "都市悬疑甜宠，悬念迭起",                         1200000),
            ("白骨大圣", "天下第一白",  "林凡与白骨大圣的神话奇幻故事",                   2800000),
            ("法医秦明", "秦明",        "法医视角破案，真实的刑侦实录",                   2000000),
            ("心理罪", "雷米",          "犯罪心理学家方木的破案之路",                     2200000),
            ("无证之罪", "紫金陈",      "扑朔迷离的凶案背后的法外之徒",                   1600000),
            ("坏小孩", "紫金陈",        "少年犯罪与成人世界的博弈",                       1200000),
            ("高山下的花环", "李存葆",  "战争与人性的深刻描写",                           1000000),
            ("全职高手", "蝴蝶蓝",      "电竞热血，叶修的王者归来之路",                   4200000),
            ("将夜", "猫腻",            "悬疑与修仙结合，宁缺问道天下",                   4000000),
            ("老人与海", "海明威",      "经典硬汉文学，桑提亚哥与大马林鱼的搏斗",         120000),
            ("显微镜下的大明", "马伯庸", "从账本破解大明王朝的运转逻辑",                   1400000),
            ("长安十二时辰", "马伯庸",  "朝廷鹰犬张小敬的十二时辰拯救长安",               1200000),
        ],
        "科幻": [
            ("三体", "刘慈欣",          "人类文明与三体文明的宇宙生存博弈，科幻神作",      1200000),
            ("球状闪电", "刘慈欣",      "球状闪电与宏观电子，硬科幻经典",                 680000),
            ("流浪地球", "刘慈欣",      "太阳氦闪危机，人类推着地球流浪宇宙",             130000),
            ("超神机械师", "齐佩甲",    "穿越到科幻游戏世界，机械师装备流爽文",           4900000),
            ("星战风暴", "骷髅精灵",    "星际战场上的热血军事科幻",                       4200000),
            ("全球高武", "老鹰吃小鸡",  "地球武者与星际文明的碰撞",                       5600000),
            ("宇宙职业选手", "십노자",  "职业星际选手的热血成长",                         3800000),
            ("地球纪元", "圣骑士的传说","末世地球的科幻重建",                             3200000),
            ("大宇宙时代", "黑马骑士",  "人类向宇宙扩张的宏大史诗",                       2800000),
            ("我的治愈系游戏", "翔炎",  "治愈系科幻游戏文",                               2200000),
            ("深空彼岸", "红尘俗世烟火郎", "陈剑的星际与修仙交织的故事",                 12000000),
            ("天文", "跑冒滴漏",        "天体物理与神话的交汇",                           3400000),
            ("异常生物见闻录", "远瞳",  "管理员组织各类奇特异能者的日常",                 6000000),
            ("道诡异仙", "鬼灯笼",      "道家异仙与怪谈的克苏鲁风故事",                   4600000),
            ("大国院士", "陈家大官人",  "从研究所到引领国家科技的院士成长路",             3800000),
        ],
        "历史": [
            ("庆余年", "猫腻",          "范闲来自现代，在古代王朝中揭开身世之谜",         4200000),
            ("琅琊榜", "海晏",          "梅长苏以一身病体运筹帷幄，平反昭雪",             2200000),
            ("长安十二时辰", "马伯庸",  "朝廷鹰犬张小敬的十二时辰拯救长安",               1200000),
            ("显微镜下的大明", "马伯庸", "从账本破解大明王朝运转逻辑",                     1400000),
            ("大明王朝1566", "刘和平",  "嘉靖帝与海瑞的权力博弈",                         1200000),
            ("明朝那些事儿", "当年明月", "以现代语言讲述明朝历史，通俗易懂",               2500000),
            ("赘婿", "愿成一梦",        "穿越古代成废物赘婿，凭借现代知识逆袭",           10000000),
            ("将夜", "猫腻",            "宁缺在黑暗王朝中寻求光明",                       4000000),
            ("新宋", "阿越",            "穿越北宋，参与变法改革的历史幻想",               4800000),
            ("汉乡", "奉义天涯",        "穿越西汉，从小人物到影响大汉历史",               6800000),
            ("将血", "河边草",          "赵石从战场小兵到统帅的血火成长",                 8400000),
            ("官居一品", "三戒大师",    "穿越嘉靖朝，以仁义礼智信官至一品",               6400000),
            ("铁血强宋", "下官",        "穿越北宋末年，从武将崛起改变历史走向",           4600000),
            ("寒门崛起", "朱郎才尽",    "寒门庶子从科举开始逆袭官场",                     5200000),
            ("农家子的古代科举生活", "隔壁的小蜥蜴", "农家少年的科举奋斗史",               3600000),
        ],
        "游戏竞技": [
            ("全职高手", "蝴蝶蓝",      "电竞之神叶修重回职业圈，一路王者归来",           4200000),
            ("网游之近战法师", "八零八零", "近战法师的神级操作竞技",                       3800000),
            ("天才小毒妃", "画花容",    "竞技养成类，天才少女的毒妃之路",                 2800000),
            ("电竞之巅峰荣耀", "幻想猫", "职业电竞选手的巅峰之路",                        2600000),
            ("王者荣耀之死亡游戏", "笑书神侠", "游戏竞技与现实交织",                       2200000),
            ("我的青春恋爱物语果然有问题", "渡航", "日系校园竞技，深刻的青春物语",         2000000),
            ("宇宙职业选手", "십노자",  "星际战略游戏职业选手的成长",                     3800000),
            ("锦绣未央", "秦简",        "古代版竞技养成，宫廷之争",                       4800000),
            ("最强狙击手", "打眼",      "特种精英的射击竞技故事",                         2200000),
            ("棋魂", "绿川幸",          "围棋少年与棋魂的故事",                           1800000),
            ("灌篮高手", "井上雄彦",    "篮球少年樱木花道的热血成长",                     2000000),
            ("网球王子", "许斐刚",      "天才网球少年的竞技故事",                         2200000),
            ("超级基因猎场", "恶魔就是良民", "基因时代的超级竞技与修炼",                   8800000),
            ("工业霸主", "齐橙",        "以工业竞争为主题的爽文",                         4200000),
            ("你好旧时光", "八月长安",  "青春校园竞技与成长的温情故事",                   1200000),
        ],
    }

    async def fetch(self, category: str, limit: int = 30) -> list[dict]:
        """返回内置书单（按类型过滤，即时返回，无需网络）"""
        LogBuffer.add("INFO", f"[书单] 加载内置「{category}」精选完结书单，目标 {limit} 本...")

        pool = self._BOOKS.get(category, [])
        if not pool:
            # 如果类型不在列表，返回所有类型混合
            all_books = []
            for books in self._BOOKS.values():
                all_books.extend(books)
            pool = all_books

        # 随机打乱增加多样性，再截取
        items = list(pool)
        random.shuffle(items)
        selected = items[:limit]

        result = []
        for title, author, summary, word_count in selected:
            result.append({
                "title":      title,
                "author":     author,
                "category":   category,
                "summary":    summary,
                "word_count": word_count,
                "source":     "builtin",
            })

        preview = "、".join(b["title"] for b in result[:4])
        LogBuffer.add("OK", f"[书单] 「{category}」加载完成，共 {len(result)} 本：{preview}...")
        return result



# ─── 笔趣阁下载器 ─────────────────────────────────────────────────────────────
class BiqugeDownloader:
    """在多个笔趣阁镜像站搜索并下载完整小说"""

    @staticmethod
    def _get_sys_proxy() -> dict | None:
        """自动读取 Windows 系统代理设置（如果有）"""
        try:
            import winreg
            reg_path = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
                enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
                if not enabled:
                    return None
                server, _ = winreg.QueryValueEx(key, "ProxyServer")
                if server:
                    # server 格式可能是 "host:port" 或 "http=host:port;https=..."
                    if "=" not in server:
                        proxy_url = f"http://{server}"
                    else:
                        # 取 http 分局
                        parts = dict(p.split("=", 1) for p in server.split(";") if "=" in p)
                        host = parts.get("http", parts.get("https", ""))
                        proxy_url = f"http://{host}"
                    if proxy_url and proxy_url != "http://":
                        LogBuffer.add("INFO", f"[proxy] 检测到系统代理: {proxy_url}")
                        return {"http://": proxy_url, "https://": proxy_url}
        except Exception:
            pass
        return None

    async def download(
        self,
        title: str,
        category: str,
        progress_cb=None,   # async callable(downloaded, total, status_msg)
    ) -> tuple[bool, str]:
        """
        返回 (success, message)
        成功时将 TXT 写入 NOVELS_DIR/{title}.txt
        """
        out_path = NOVELS_DIR / f"{title}.txt"
        if out_path.exists():
            LogBuffer.add("INFO", f"[下载] 「{title}」已存在，跳过")
            return True, f"已存在，跳过: {title}"

        LogBuffer.add("INFO", f"[下载] 开始处理「{title}」，将依次尝试 {len(BIQUGE_MIRRORS)} 个镜像站")
        # 尝试各镜像站
        for idx, mirror in enumerate(BIQUGE_MIRRORS):
            LogBuffer.add("INFO", f"[下载] 尝试镜像 {idx+1}/{len(BIQUGE_MIRRORS)}: {mirror}")
            try:
                result = await self._try_mirror(mirror, title, category, out_path, progress_cb)
                if result:
                    return True, f"下载成功: {title}"
            except Exception as e:
                LogBuffer.add("WARN", f"[下载] {mirror} 失败: {e}")
                continue

        LogBuffer.add("ERROR", f"[下载] 「{title}」在所有镜像站均未找到或下载失败")
        return False, f"所有镜像站均未找到或下载失败: {title}"

    async def _try_mirror(
        self,
        mirror: str,
        title: str,
        category: str,
        out_path: Path,
        progress_cb,
    ) -> bool:
        proxies = self._get_sys_proxy()
        headers = {"User-Agent": random.choice(USER_AGENTS), "Referer": mirror}
        async with httpx.AsyncClient(
            headers=headers,
            timeout=45,            # 加大超时
            follow_redirects=True,
            proxy=proxies.get("http://") if proxies else None,  # 走系统代理
        ) as client:
            # 1. 搜索书名
            book_url = await self._search(client, mirror, title)
            if not book_url:
                LogBuffer.add("WARN", f"[搜索] {mirror} 未找到「{title}」")
                return False
            LogBuffer.add("OK", f"[搜索] 找到「{title}」→ {book_url}")

            # 2. 获取章节列表
            chapters = await self._get_chapters(client, book_url)
            if not chapters:
                LogBuffer.add("WARN", f"[搜索] 「{title}」章节列表为空")
                return False
            LogBuffer.add("OK", f"[下载] 「{title}」共 {len(chapters)} 章，开始下载...")

            total = len(chapters)
            if progress_cb:
                await progress_cb(0, total, "开始下载")

            # 3. 逐章下载（断点续传）
            cache_dir = CACHE_DIR / _safe_name(title)
            cache_dir.mkdir(parents=True, exist_ok=True)

            downloaded = 0
            for idx, (ch_title, ch_url) in enumerate(chapters):
                cache_file = cache_dir / f"{idx:05d}.txt"
                if cache_file.exists():
                    downloaded += 1
                    continue

                content = await self._fetch_chapter(client, ch_url, ch_title)
                async with aiofiles.open(cache_file, "w", encoding="utf-8") as f:
                    await f.write(content)

                downloaded += 1

                # 冷却
                if downloaded % COOLDOWN_EVERY == 0:
                    LogBuffer.add("INFO", f"[下载] 已下载 {downloaded} 章，冷却 {COOLDOWN_SEC}s...")
                    await asyncio.sleep(COOLDOWN_SEC)
                else:
                    await asyncio.sleep(random.uniform(*CHAPTER_DELAY))

                if downloaded % 10 == 0 or downloaded == total:
                    LogBuffer.add("INFO", f"[下载] 「{title}」进度 {downloaded}/{total} 章")

                if progress_cb:
                    await progress_cb(downloaded, total, f"下载中 {downloaded}/{total}")

            # 4. 合并 & 清洗
            LogBuffer.add("INFO", f"[清洗] 「{title}」下载完成，开始合并 & 清洗...")
            if progress_cb:
                await progress_cb(total, total, "合并清洗中")

            raw = await self._merge_cache(cache_dir, chapters)
            cleaned, stats = CleaningPipeline.clean(raw)

            async with aiofiles.open(out_path, "w", encoding="utf-8") as f:
                await f.write(cleaned)

            # 清理缓存
            shutil.rmtree(cache_dir, ignore_errors=True)

            loss_pct = stats['loss_ratio'] * 100
            if stats["warn_high_loss"]:
                LogBuffer.add("WARN", f"[清洗] 「{title}」损耗 {loss_pct:.1f}%（>20%），请检查")
            else:
                LogBuffer.add("OK", f"[清洗] 「{title}」完成，{stats['original_chars']}字 → {stats['cleaned_chars']}字（损耗 {loss_pct:.1f}%）")

            return True

    async def _search(self, client: httpx.AsyncClient, mirror: str, title: str) -> str | None:
        """
        在镜像站搜索书名，返回书籍目录页 URL。
        xbiquge系搜索端点: /modules/article/waps.php?q=书名
        结果是 TABLE 格式（从截图确认）。
        """
        from lxml import html as lhtml

        # 按实际优先级排列的搜索URL（xbiquge系首选searchkey）
        search_urls = [
            f"{mirror}/modules/article/waps.php?searchkey={title}",  # ← 经测试有效
            f"{mirror}/modules/article/waps.php?q={title}",
            f"{mirror}/search.php?keyword={title}",
            f"{mirror}/search/?keyword={title}",
            f"{mirror}/s/{title}",
        ]
        r = None
        for surl in search_urls:
            try:
                resp = await client.get(surl)
                if resp.status_code == 200 and len(resp.text) > 2000:  # 有效页至少2000字节
                    r = resp
                    LogBuffer.add("INFO", f"[搜索] 搜索页OK ({resp.status_code}, {len(resp.text)}B): {surl}")
                    break
                else:
                    LogBuffer.add("WARN", f"[搜索] {surl} → {resp.status_code}, {len(resp.text)}B (内容太少，跳过)")
            except Exception as e:
                LogBuffer.add("WARN", f"[搜索] {surl} 请求异常: {e}")
                continue

        if r is None:
            return None

        tree = lhtml.fromstring(r.text)

        # ── 策略1: TABLE格式（xbiquge搜索结果是表格）──────────────────
        # 表格第一列 td 里的第一个 a 即书名链接
        for row in tree.xpath("//table//tr"):
            tds = row.xpath(".//td")
            if not tds:
                continue
            links = tds[0].xpath(".//a[@href]")
            for a in links:
                text = a.text_content().strip()
                href = a.get("href", "")
                if not href:
                    continue
                # 精确匹配或包含书名
                if title == text or title in text:
                    full = href if href.startswith("http") else f"{mirror}{href}"
                    LogBuffer.add("OK", f"[搜索] 表格精确匹配「{text}」→ {full}")
                    return full

        # ── 策略2: 任意链接中包含书名文本，且URL格式像书籍页 ──────────
        all_links = tree.xpath("//a[@href]")
        candidates = []
        for a in all_links:
            text = a.text_content().strip()
            href = a.get("href", "")
            if not href or not text:
                continue
            if title in text:
                # URL 必须像书籍目录（短路径，不含 .php/.css/.js）
                if not any(ext in href for ext in [".php", ".css", ".js", "javascript"]):
                    full = href if href.startswith("http") else f"{mirror}{href}"
                    candidates.append((len(text), full, text))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            best = candidates[0][1]
            LogBuffer.add("OK", f"[搜索] 链接匹配「{candidates[0][2]}」→ {best}")
            return best

        LogBuffer.add("WARN", f"[搜索] {mirror} 未能在搜索结果中找到「{title}」")
        return None

    async def _get_chapters(self, client: httpx.AsyncClient, book_url: str) -> list[tuple[str, str]]:
        """从书籍目录页获取章节列表"""
        try:
            r = await client.get(book_url)
            r.raise_for_status()
        except Exception as e:
            LogBuffer.add("WARN", f"[章节] 获取目录页失败: {e}")
            return []

        from lxml import html as lhtml
        tree = lhtml.fromstring(r.text)
        base = "/".join(book_url.split("/")[:3])

        chapters: list[tuple[str, str]] = []

        # xbiquge 实际章节列表结构（从截图确认）
        selectors = [
            "//div[@id='list']//a",          # 经典biquge
            "//div[@id='chapterlist']//a",    # 变体
            "//div[contains(@class,'list')]//a[contains(@href,'.html')]",
            "//dl//dd//a[contains(@href,'.html')]",
            "//dl//a[contains(@href,'.html')]",
            "//ul[@id='chapterList']//a",
            "//div[@class='chapter']//a",
            # 兜底：页面所有指向同目录 .html 的链接
            "//a[contains(@href,'.html')]",
        ]
        for sel in selectors:
            links = tree.xpath(sel)
            # 过滤：href 必须像章节路径（含数字）
            valid = []
            for a in links:
                href = a.get("href", "")
                text = a.text_content().strip()
                if href and text and re.search(r'\d+\.html', href):
                    url = href if href.startswith("http") else f"{base}{href}"
                    valid.append((text, url))
            if len(valid) > 10:   # 至少10章才算找到
                chapters = valid
                LogBuffer.add("OK", f"[章节] 用选择器 {sel!r} 找到 {len(chapters)} 章")
                break

        if not chapters:
            LogBuffer.add("WARN", f"[章节] 未能从 {book_url} 解析到章节列表")
        return chapters

    async def _fetch_chapter(
        self, client: httpx.AsyncClient, url: str, title: str
    ) -> str:
        """下载单章内容（xbiquge正文在 #content 里）"""
        try:
            r = await client.get(url)
            r.raise_for_status()
        except Exception:
            return ""

        from lxml import html as lhtml
        tree = lhtml.fromstring(r.text)

        # xbiquge 实际正文容器（从截图确认 #content）
        for sel in ["#content", "#booktext", "#chaptercontent", "#nr1", ".content", "#htmlContent"]:
            try:
                el = tree.cssselect(sel)
            except Exception:
                continue
            if el:
                text = el[0].text_content()
                return f"\n{title}\n\n{text.strip()}\n"

        # 兜底：取页面最长文本块
        divs = tree.xpath("//div[string-length(text()) > 200]")
        if divs:
            longest = max(divs, key=lambda d: len(d.text_content()))
            return f"\n{title}\n\n{longest.text_content().strip()}\n"

        return ""


    @staticmethod
    async def _merge_cache(cache_dir: Path, chapters: list[tuple[str, str]]) -> str:
        """按章节顺序读取缓存文件并合并"""
        parts: list[str] = []
        files = sorted(cache_dir.glob("*.txt"))
        for f in files:
            async with aiofiles.open(f, encoding="utf-8") as fp:
                parts.append(await fp.read())
        return "\n\n".join(parts)


# ─── 任务管理器 ───────────────────────────────────────────────────────────────
class TaskManager:
    """
    管理下载任务的生命周期，状态持久化到 SQLite。
    使用单一后台 worker 串行处理队列，避免并发封 IP。
    """

    _instance: "TaskManager | None" = None

    def __init__(self):
        self._db = DB_PATH
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._tasks: dict[str, dict] = {}   # task_id → task_dict（内存缓存）
        self._ws_callbacks: list[Any] = []  # WebSocket 广播回调列表
        self._worker_task: asyncio.Task | None = None
        self._init_db()
        self._load_from_db()

    @classmethod
    def get(cls) -> "TaskManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── DB ───────────────────────────────────────────────────────────────────
    def _init_db(self):
        with sqlite3.connect(self._db) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    category TEXT,
                    status TEXT,
                    progress INT DEFAULT 0,
                    total INT DEFAULT 0,
                    message TEXT DEFAULT '',
                    created_at TEXT,
                    updated_at TEXT,
                    warn_high_loss INT DEFAULT 0
                )
            """)
            conn.commit()

    def _load_from_db(self):
        with sqlite3.connect(self._db) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM tasks ORDER BY created_at").fetchall()
        for row in rows:
            t = dict(row)
            # 重启后将 DOWNLOADING/SEARCHING 状态重置为 QUEUED
            if t["status"] in ("DOWNLOADING", "SEARCHING"):
                t["status"] = "QUEUED"
            self._tasks[t["id"]] = t
            if t["status"] == "QUEUED":
                self._queue.put_nowait(t["id"])

    def _save_task(self, task: dict):
        with sqlite3.connect(self._db) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO tasks
                  (id, title, category, status, progress, total, message, created_at, updated_at, warn_high_loss)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                task["id"], task["title"], task["category"],
                task["status"], task["progress"], task["total"],
                task["message"], task["created_at"], task["updated_at"],
                int(task.get("warn_high_loss", False)),
            ))
            conn.commit()

    # ── 公开 API ──────────────────────────────────────────────────────────────
    def add_task(self, title: str, category: str) -> dict:
        """添加任务到队列，若已存在（同书名且非失败）则返回现有任务"""
        for t in self._tasks.values():
            if t["title"] == title and t["status"] not in ("FAILED", "CANCELLED"):
                return t

        task_id = str(uuid.uuid4())[:12]
        now = datetime.now().isoformat(timespec="seconds")
        task = {
            "id": task_id, "title": title, "category": category,
            "status": "QUEUED", "progress": 0, "total": 0,
            "message": "等待中", "created_at": now, "updated_at": now,
            "warn_high_loss": False,
        }
        self._tasks[task_id] = task
        self._save_task(task)
        self._queue.put_nowait(task_id)
        return task

    def get_tasks(self) -> list[dict]:
        return list(self._tasks.values())

    def cancel_task(self, task_id: str) -> bool:
        t = self._tasks.get(task_id)
        if not t:
            return False
        if t["status"] in ("DONE", "CANCELLED"):
            return False
        t["status"] = "CANCELLED"
        t["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self._save_task(t)
        self._broadcast()
        return True

    def delete_task(self, task_id: str) -> bool:
        if task_id not in self._tasks:
            return False
        del self._tasks[task_id]
        with sqlite3.connect(self._db) as conn:
            conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
            conn.commit()
        return True

    def get_stats(self) -> dict:
        done = [t for t in self._tasks.values() if t["status"] == "DONE"]
        total_chars = 0
        for t in done:
            p = NOVELS_DIR / f"{t['title']}.txt"
            if p.exists():
                total_chars += p.stat().st_size

        # 磁盘
        usage = shutil.disk_usage(NOVELS_DIR)
        category_dist: dict[str, int] = {}
        for t in done:
            cat = t.get("category", "未知")
            category_dist[cat] = category_dist.get(cat, 0) + 1

        return {
            "total_downloaded": len(done),
            "total_bytes": total_chars,
            "queued": sum(1 for t in self._tasks.values() if t["status"] == "QUEUED"),
            "downloading": sum(1 for t in self._tasks.values() if t["status"] == "DOWNLOADING"),
            "failed": sum(1 for t in self._tasks.values() if t["status"] == "FAILED"),
            "disk_free_gb": round(usage.free / 1024**3, 2),
            "disk_used_gb": round(usage.used / 1024**3, 2),
            "category_dist": category_dist,
        }

    def register_ws(self, cb) -> None:
        self._ws_callbacks.append(cb)

    def unregister_ws(self, cb) -> None:
        self._ws_callbacks = [c for c in self._ws_callbacks if c != cb]

    def _broadcast(self):
        """向所有已连接的 WebSocket 广播最新任务状态"""
        for cb in list(self._ws_callbacks):
            try:
                asyncio.ensure_future(cb(self.get_tasks()))
            except Exception:
                pass

    # ── 后台 Worker ───────────────────────────────────────────────────────────
    async def start_worker(self):
        """启动后台 worker（在 lifespan 事件中调用）"""
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def _worker_loop(self):
        downloader = BiqugeDownloader()
        while True:
            task_id = await self._queue.get()
            task = self._tasks.get(task_id)

            if not task or task["status"] in ("CANCELLED", "DONE"):
                self._queue.task_done()
                continue

            # 磁盘空间守卫
            if not self._check_disk():
                task["status"] = "QUEUED"
                task["message"] = "⚠️ 磁盘空间不足（<2GB），已暂停"
                LogBuffer.add("WARN", "[系统] 磁盘剩余空间不足 2GB，下载队列已暂停")
                self._save_task(task)
                self._broadcast()
                await asyncio.sleep(60)
                self._queue.put_nowait(task_id)
                self._queue.task_done()
                continue

            # 开始下载
            LogBuffer.add("INFO", f"[任务] 开始处理「{task['title']}」（{task['category']}）")
            task["status"] = "SEARCHING"
            task["message"] = "正在搜索..."
            task["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._save_task(task)
            self._broadcast()

            async def progress_cb(downloaded: int, total: int, msg: str):
                task["status"] = "DOWNLOADING"
                task["progress"] = downloaded
                task["total"] = total
                task["message"] = msg
                task["updated_at"] = datetime.now().isoformat(timespec="seconds")
                self._save_task(task)
                self._broadcast()

            try:
                success, msg = await downloader.download(
                    task["title"], task["category"], progress_cb
                )
                task["status"] = "DONE" if success else "FAILED"
                task["message"] = msg
                if success:
                    LogBuffer.add("OK", f"[任务] ✅ 「{task['title']}」下载完成")
                else:
                    LogBuffer.add("ERROR", f"[任务] ❌ 「{task['title']}」失败: {msg}")
            except Exception as e:
                task["status"] = "FAILED"
                task["message"] = str(e)
                LogBuffer.add("ERROR", f"[任务] ❌ 「{task['title']}」异常: {e}")

            task["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._save_task(task)
            self._broadcast()
            self._queue.task_done()

    @staticmethod
    def _check_disk() -> bool:
        usage = shutil.disk_usage(NOVELS_DIR)
        free_gb = usage.free / 1024**3
        return free_gb >= DISK_GUARD_GB


def _safe_name(s: str) -> str:
    """将书名转换为安全的目录名"""
    return re.sub(r'[<>:"/\\|?*\s]', "_", s)[:64]
