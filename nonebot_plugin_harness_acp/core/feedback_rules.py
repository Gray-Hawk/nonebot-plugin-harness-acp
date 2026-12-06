"""Rules for NB task notes and post-delivery ACP relay.

Rules are reloaded from feedback_rules.yaml on use; missing or invalid rules
fall back to the built-in punctuation note. Selectors never intercept delivery.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import yaml
from nonebot import logger

from ..config import resolve_custom_dir
from .decision_contract import ENVELOPE_FIELD_NAMES

_RULES_FILENAME = "feedback_rules.yaml"
_LEGACY_JSON_FILENAME = "feedback_rules.json"

# 带引号的“字段名 + 冒号”形态 = 信封残片的指纹(宁窄勿滥:不接受纯引号词)。
_QUOTED_ENVELOPE_FIELD_RE = re.compile(
    r'"(?:' + "|".join(re.escape(n) for n in ENVELOPE_FIELD_NAMES) + r')"\s*:'
)

# 关键词位置切句:中英句末标点 + 分号 + 换行(句首/句尾的“句”按此拆)。
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")

# 加载时静态预检灾难性回溯形态。
# 检测“组内含 +/* 量词、组外又紧跟 +/* 量词”的嵌套量词(如 (a+)+、(\w+)*),
# 命中即拒收该规则——这类写法在不匹配时指数爆炸,会同步卡死整个事件循环。
# 首版从窄:只抓括号不嵌套的两层形态;(x|x)* 重叠分支、(a{2,})+ 花括号嵌套、
# (a+(b+))+ 多层嵌套暂不抓(宁窄勿滥,误拒会让合法规则失效)。
# 备选(未实施,乙方案):换装第三方 regex 库做运行时 timeout 保护——能覆盖全部
# 回溯形态而非仅嵌套量词,代价是 venv 加依赖;需要时在 nb venv 装 regex 并改
# matches() 传 timeout 即可。
_DANGEROUS_NESTED_QUANT_RE = re.compile(r"\((?:\?[:=!]?)?[^()]*[+*][^()]*\)[+*]")

_POSITIONS = ("full", "head", "tail")
_MATCHES = ("", "envelope_json")
_ACTIONS = ("note", "relay")
_WHERES = ("reply", "interim", "all")


@dataclass
class FeedbackRule:
    name: str
    regex: "re.Pattern[str] | None"
    where: str  # reply / all
    action: str  # note / relay
    note: str = ""
    prompt: str = ""  # ACP relay 提示词覆盖
    cooldown_sec: float = 0.0  # note 去重窗口，0 = 24h
    keywords: tuple[str, ...] = ()
    position: str = "full"  # full / head / tail(只约束 keywords)
    match: str = ""  # "" = 正则+关键词;envelope_json = 内置硬形态检测器

    def matches(self, text: str) -> bool:
        """统一命中判定(所有消费点只走这里,别各自 rule.regex.search)。"""
        if not text:
            return False
        if self.match == "envelope_json":
            return detect_envelope_residue(text)
        if self.regex is not None and self.regex.search(text):
            return True
        if self.keywords and _keyword_hit(text, self.keywords, self.position):
            return True
        return False


# 内置默认规则。pattern 用窄表,宁可漏不可滥。
# 落盘形态(=feedback_rules.example.yaml 的注释版)与这里逐字段同义。
_BUILTIN_RULES = (
    {
        "name": "doc-quote",
        "pattern": r"[「」]",
        "where": "all",
        "action": "note",
        "note": "群聊要求全角标点，你上一轮的消息里出现了直角引号，双引号请用“”。",
    },
)


def _keyword_hit(text: str, keywords: tuple[str, ...], position: str) -> bool:
    """关键词命中判定。position 只约束关键词:full=全文;head/tail=首句/末句。

    句按 [。！？!?；;\\n] 拆;没有句末标点时整段算一句(startswith/endswith 的
    窄口径自然被覆盖)。
    """
    if position == "full":
        return any(k in text for k in keywords)
    segments = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not segments:
        return False
    scope = segments[0] if position == "head" else segments[-1]
    return any(k in scope for k in keywords)


def detect_envelope_residue(text: str) -> bool:
    """Recognize a narrow lexical fragment without parsing or altering ACP text.

    A quoted key and colon are required. Fenced JSON discussions are exempt;
    ordinary mentions of a field name are not a match.
    """
    return bool(text and "```" not in text and _QUOTED_ENVELOPE_FIELD_RE.search(text))


_warned = False
_legacy_warned = False


def _parse_rule(raw: dict) -> FeedbackRule | None:
    try:
        name = str(raw["name"]).strip()
        action = str(raw.get("action") or "note")
        where = str(raw.get("where") or "reply")
        position = str(raw.get("position") or "full")
        match = str(raw.get("match") or "")
        if not name or where not in _WHERES or action not in _ACTIONS:
            raise ValueError("name/where/action 非法")
        if position not in _POSITIONS:
            raise ValueError(f"position 非法: {position!r}")
        if match not in _MATCHES:
            raise ValueError(f"match 非法: {match!r}")

        raw_kw = raw.get("keywords")
        keywords: tuple[str, ...] = ()
        if raw_kw is not None:
            if isinstance(raw_kw, str):  # 单串宽容成单元素表
                raw_kw = [raw_kw]
            if not isinstance(raw_kw, list):
                raise ValueError("keywords 必须是字符串列表")
            keywords = tuple(str(k).strip() for k in raw_kw if str(k).strip())

        raw_pattern = raw.get("pattern")
        regex = None
        if raw_pattern:
            pattern_str = str(raw_pattern)
            # 嵌套量词静态预检,灾难形态拒收(其余规则不受影响)。
            if _DANGEROUS_NESTED_QUANT_RE.search(pattern_str):
                raise ValueError("正则含嵌套量词,灾难性回溯风险,拒收该规则")
            regex = re.compile(pattern_str)
        if regex is None and not keywords and match != "envelope_json":
            raise ValueError("规则没有任何检出手段(pattern/keywords/match)")

        note = str(raw.get("note") or "")
        if action == "note" and not note:
            raise ValueError("action=note 缺 note 文案")
        return FeedbackRule(
            name=name, regex=regex, where=where, action=action,
            note=note, prompt=str(raw.get("prompt") or ""),
            cooldown_sec=float(raw.get("cooldown_sec") or 0),
            keywords=keywords, position=position, match=match,
        )
    except Exception as exc:
        logger.warning(f"[ACP feedback-rules] 规则解析失败跳过 ({raw.get('name')!r}): {exc}")
        return None


def load_rules() -> list[FeedbackRule]:
    """加载反馈规则(feedback_rules.yaml)。文件缺失/坏档/空规则 → 内置默认。

    现读现用,无缓存。旧 feedback_rules.json 存在时 WARN 提示迁移(不双轨,已忽略)。
    """
    global _warned, _legacy_warned
    custom_dir = resolve_custom_dir()
    if custom_dir is None:
        return _load_builtin()
    path = custom_dir / _RULES_FILENAME
    if not path.is_file():
        legacy = custom_dir / _LEGACY_JSON_FILENAME
        if legacy.is_file() and not _legacy_warned:
            logger.warning(
                f"[ACP feedback-rules] 检测到旧规则文件 {legacy.name}(JSON),已不再读取"
                f"——请迁移为 {_RULES_FILENAME}(YAML,支持注释),迁移后删除旧文件"
            )
            _legacy_warned = True
        return _load_builtin()

    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        version = doc.get('version') if isinstance(doc, dict) else None
        if type(version) is not int or version != 2:
            raise ValueError('不支持的 version，当前仅支持整数 2')
        raws = doc.get("rules") if isinstance(doc, dict) else None
        if not isinstance(raws, list) or not raws:
            raise ValueError("rules 缺失或为空")
        rules = [r for r in (_parse_rule(x) for x in raws if isinstance(x, dict)) if r is not None]
        if not rules:
            raise ValueError("全部规则解析失败")
        return rules
    except Exception as exc:
        if not _warned:
            logger.warning(f"[ACP feedback-rules] 规则文件不可用,回退内置默认: {exc}")
            _warned = True
        return _load_builtin()


def _load_builtin() -> list[FeedbackRule]:
    return [r for r in (_parse_rule(dict(x)) for x in _BUILTIN_RULES) if r is not None]
