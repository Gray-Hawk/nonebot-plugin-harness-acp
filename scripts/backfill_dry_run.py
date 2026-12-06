#!/usr/bin/env python3
"""生产数据 backfill **dry-run**：只读副本 + 分类／排除／隔离／成本报告。

口径与边界（任务卡 E-4）：

* 生产库只以 ``mode=ro`` 打开，先把本次要评估的压缩摘要行复制成一个独立 SQLite
  副本（``<copy-dir>/backfill-copy.db``），后续过滤只读副本；
* 不写生产库、不调模型、不建索引，因此报告里的成本是**估算**而不是实测账单；
* 报告不落摘要正文，也不落真实会话号：scope 只出 ``sha256(scope)[:8]`` 标签；
* 摘要来自显式提供的源库中写有 ``messages._compressed_summary = 1`` 的行，不是 NB 侧的 ``facts.db``。

用法::

    python scripts/backfill_dry_run.py \
        --source /path/to/exported-state.db \
        --copy-dir <private>/reports/backfill-dry-run/copy \
        --out-dir  <private>/reports/backfill-dry-run

退出码：0 = 已出报告；2 = 源库缺失／不可读（不写任何报告）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时的导入路径
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.ingest import structural_filter  # noqa: E402 - 复用线上结构过滤

CST = timezone(timedelta(hours=8))
COPY_NAME = "backfill-copy.db"
HASH_BYTES_LIMIT = 256 * 1024 * 1024
#: 疑似凭据只做计数与隔离，绝不落正文。
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)api[_-]?key\s*[:=]"),
    re.compile(r"(?i)token\s*[:=]"),
    re.compile(r"(?i)password\s*[:=]"),
    re.compile(r"密码\s*[:=]"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
SCOPE_RE = re.compile(
    r"(?:(acp|hermes)-)?(?:qqtpc|onebotv11|onebotv12|milky|icqq)\+(group|private)\+(\d+)(?:-g\d+)?"
)


def _now() -> str:
    return datetime.now(tz=CST).isoformat(timespec="seconds")


def _sha256(path: Path) -> str | None:
    if path.stat().st_size > HASH_BYTES_LIMIT:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scope_label(session_id: str) -> tuple[str | None, str | None]:
    """会话号 → 规范 scope 与 kind；无法映射返回 (None, None)。

    ``onebotv11``/``milky`` 等传输层按 QQTPC canonical 口径合并为 ``qqtpc``，
    与评测集的 scope 映射保持一致。
    """
    scope, kind, _ = _classify_key(session_id)
    return scope, kind


def _classify_key(session_id: str) -> tuple[str | None, str | None, str]:
    match = SCOPE_RE.fullmatch(str(session_id or "").strip())
    if match is None:
        return None, None, 'unmapped'
    prefix, kind, target = match.groups()
    key_format = 'acp' if prefix == 'acp' else 'historical' if prefix else 'unprefixed'
    return f"qqtpc:{kind}:{target}", kind, key_format


def _scope_hash(scope: str) -> str:
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:8]


def _secret_like(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def _read_source(source: Path, limit: int) -> list[tuple]:
    query = (
        "SELECT id, session_id, role, timestamp, content FROM messages "
        "WHERE _compressed_summary = 1 AND content IS NOT NULL "
        "AND length(trim(content)) > 0 ORDER BY id"
    )
    params: list[Any] = []
    if limit > 0:
        query += " LIMIT ?"
        params.append(int(limit))
    con = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    con.execute("pragma query_only=1")
    try:
        return list(con.execute(query, params))
    finally:
        con.close()


def _write_copy(copy_path: Path, rows: list[tuple]) -> None:
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    if copy_path.exists():
        copy_path.unlink()
    con = sqlite3.connect(copy_path)
    try:
        con.execute(
            "CREATE TABLE summaries(row_id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, "
            "timestamp REAL, chars INTEGER, content TEXT)"
        )
        con.executemany(
            "INSERT INTO summaries(row_id, session_id, role, timestamp, chars, content) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (row_id, session_id, role, timestamp, len(content or ""), content or "")
                for row_id, session_id, role, timestamp, content in rows
            ],
        )
        con.commit()
    finally:
        con.close()


def analyse(copy_path: Path) -> dict[str, Any]:
    """只读副本上跑结构过滤与隔离分类：返回计数，绝不外带正文。"""
    con = sqlite3.connect(f"file:{copy_path}?mode=ro", uri=True)
    con.execute("pragma query_only=1")
    try:
        rows = list(
            con.execute(
                "SELECT row_id, session_id, role, chars, content FROM summaries ORDER BY row_id"
            )
        )
    finally:
        con.close()

    accepted = excluded_empty = quarantined_secret = 0
    kept_chars = removed_chars = 0
    by_reason: dict[str, int] = {}
    roles: dict[str, int] = {}
    scopes: dict[str, dict[str, Any]] = {}
    key_formats = dict.fromkeys(('acp', 'historical', 'unprefixed', 'unmapped'), 0)
    unmapped = 0
    input_chars = 0

    for _row_id, session_id, role, chars, content in rows:
        input_chars += int(chars)
        roles[str(role or "")] = roles.get(str(role or ""), 0) + 1
        scope, kind, key_format = _classify_key(session_id)
        key_formats[key_format] += 1
        if scope is None:
            unmapped += 1
        else:
            bucket = scopes.setdefault(
                _scope_hash(scope), {"scope": scope, "kind": kind, "summaries": 0}
            )
            bucket["summaries"] += 1
        filtered = structural_filter(content)
        kept_chars += len(filtered.text)
        removed_chars += int(filtered.removed_chars)
        for reason, count in filtered.reasons.items():
            by_reason[str(reason)] = by_reason.get(str(reason), 0) + int(count)
        if not filtered.text.strip():
            excluded_empty += 1
            continue
        accepted += 1
        if _secret_like(filtered.text):
            quarantined_secret += 1

    # scope 标签可回查，但接口只给哈希；这里在报告里保留 scope 原文会泄露群号，
    # 因此连 kind 也只按聚合计数给出。
    by_kind: dict[str, int] = {}
    for bucket in scopes.values():
        kind = str(bucket.get("kind") or "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + int(bucket["summaries"])

    return {
        "input": {
            "summaries": len(rows),
            "chars": input_chars,
            "roles": roles,
            "scopes": len(scopes),
            "unmapped": unmapped,
            "key_formats": key_formats,
        },
        "filter": {
            "accepted": accepted,
            "excluded_empty": excluded_empty,
            "kept_chars": kept_chars,
            "removed_chars": removed_chars,
            "by_reason": dict(sorted(by_reason.items())),
        },
        "isolation": {
            "scopes": {label: bucket["summaries"] for label, bucket in sorted(scopes.items())},
            "scope_kinds": dict(sorted(by_kind.items())),
            "unmapped": unmapped,
            "quarantined_secret_like": quarantined_secret,
        },
        "cost": _cost(accepted, kept_chars, len(rows)),
    }


def _cost(accepted: int, kept_chars: int, summaries: int) -> dict[str, Any]:
    """成本估算：字符 → 令牌、抽取调用、嵌入调用与墙钟下界／上界。"""
    embed_ms = 5.82  # 参考暖态单条嵌入耗时（ms，随硬件与负载波动）
    facts_per_summary = {"1": accepted, "2": accepted * 2, "4": accepted * 4}
    embedding_seconds = {
        key: round(value * embed_ms / 1000.0, 3) for key, value in facts_per_summary.items()
    }
    return {
        "estimated": True,
        "note": (
            "估算口径：抽取调用数=可入库摘要数；令牌按字符数给上下界（中文≈1 字 1 token）；"
            "嵌入调用按每摘要 1/2/4 条事实三档；嵌入耗时按参考暖态 5.82 ms/条。"
            "未调用真实模型，不含网关排队与重试成本。"
        ),
        "extract_calls": accepted,
        "summaries": summaries,
        "input_chars": kept_chars,
        "estimated_input_tokens": kept_chars,
        "estimated_input_tokens_low": int(kept_chars * 0.5),
        "facts_per_summary": facts_per_summary,
        "embedding_calls": facts_per_summary,
        "estimated_embedding_seconds": embedding_seconds,
        "estimated_embedding_ms_per_fact": embed_ms,
        "extract_timeout_seconds": 45.0,
        "worst_case_wall_clock_seconds": round(accepted * 45.0, 1),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    meta = report["meta"]
    data = report["input"]
    filt = report["filter"]
    iso = report["isolation"]
    cost = report["cost"]
    lines = [
        "# 长期记忆 backfill dry-run（生产副本）",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 源库：`{meta['source_path']}`（只读；sha256={meta['source_sha256'] or '未计算(>256MiB)'}）",
        f"- 源库字节不变：{'是' if meta['source_unchanged'] else '否'}",
        f"- 副本：`{meta['copy_path']}`（dry-run 只读此文件）",
        f"- 模式：{meta['mode']}；上限：{meta['limit'] or '不限'}",
        "",
        "> 报告中不含摘要正文，也不含真实会话号：scope 只给 `sha256(scope)[:8]` 标签。",
        "",
        "## 输入",
        "",
        f"- 压缩摘要行：{data['summaries']} 条 / {data['chars']} 字符，覆盖 {data['scopes']} 个可映射域",
        f"- 无法映射到 scope 的会话：{data['unmapped']}",
        f"- 会话键格式：{data['key_formats']}",
        f"- 角色分布：{data['roles']}",
        "",
        "## 结构过滤（memory/ingest.py structural_filter）",
        "",
        f"- 可入库：{filt['accepted']}；过滤后为空：{filt['excluded_empty']}",
        f"- 保留字符：{filt['kept_chars']}；删除字符：{filt['removed_chars']}",
        f"- 删除行原因：{filt['by_reason'] or '（无）'}",
        "",
        "## 隔离",
        "",
        f"- 可映射域：{[f'{label}×{count}' for label, count in iso['scopes'].items()]}",
        f"- 按域类型：{iso['scope_kinds']}",
        f"- 未映射（不能入库，需人工给 scope）：{iso['unmapped']}",
        f"- 疑似凭据（应隔离，不入抽取）：{iso['quarantined_secret_like']}",
        "",
        "## 成本（估算，非账单）",
        "",
        f"- 抽取调用：{cost['extract_calls']} 次（每条可入库摘要一次）",
        f"- 输入字符：{cost['input_chars']}；令牌估算 {cost['estimated_input_tokens_low']}–{cost['estimated_input_tokens']}",
        f"- 嵌入调用（每摘要 1/2/4 条事实）：{cost['embedding_calls']}",
        f"- 嵌入耗时估算：{cost['estimated_embedding_seconds']} 秒（{cost['estimated_embedding_ms_per_fact']} ms/条，E0 实测 P50）",
        f"- 抽取墙钟上界（{cost['extract_timeout_seconds']}s/次超时）：{cost['worst_case_wall_clock_seconds']} 秒",
        "",
        "## 边界",
        "",
        "- 本轮**没有**写生产库、没有建索引、没有调用真实模型；apply 不在本脚本内。",
        "- 未映射会话与疑似凭据必须在真正 backfill 前人工定夺（补 scope / 排除）。",
        "- 成本按字符与实测嵌入延迟推算，不含网关排队、重试与抽取模型自身耗时。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="长期记忆 backfill dry-run（只读副本）")
    parser.add_argument("--source", required=True, help="包含压缩摘要的源数据库（只读打开）")
    parser.add_argument("--copy-dir", required=True, help="副本目录（写 backfill-copy.db）")
    parser.add_argument("--out-dir", required=True, help="报告输出目录")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少条摘要（0=全部）")
    args = parser.parse_args(argv)

    source = Path(args.source).expanduser()
    if not source.is_file():
        print(f"源库不存在或不可读：{source}", file=sys.stderr)
        return 2

    before = {"size": source.stat().st_size, "mtime": source.stat().st_mtime}
    digest_before = _sha256(source)
    try:
        rows = _read_source(source, int(args.limit))
    except sqlite3.Error as exc:
        print(f"读取源库失败：{type(exc).__name__}", file=sys.stderr)
        return 2
    after = {"size": source.stat().st_size, "mtime": source.stat().st_mtime}

    copy_dir = Path(args.copy_dir).expanduser()
    copy_path = copy_dir / COPY_NAME
    _write_copy(copy_path, rows)
    analysis = analyse(copy_path)

    out_dir = Path(args.out_dir).expanduser()
    report = {
        "meta": {
            "generated_at": _now(),
            "mode": "message-compaction-summaries (messages._compressed_summary=1)",
            "source_path": str(source),
            "source_size": before["size"],
            "source_sha256": digest_before,
            "source_unchanged": before == after and digest_before in (None, _sha256(source)),
            "copy_path": str(copy_path),
            "limit": int(args.limit) or None,
        },
        **analysis,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_markdown(report) + "\n", encoding="utf-8")

    filt = report["filter"]
    print(
        "backfill dry-run：摘要 {summaries} 条；可入库 {accepted}；过滤后为空 {excluded}；"
        "未映射 {unmapped}；疑似凭据 {secret}".format(
            summaries=report["input"]["summaries"],
            accepted=filt["accepted"],
            excluded=filt["excluded_empty"],
            unmapped=report["isolation"]["unmapped"],
            secret=report["isolation"]["quarantined_secret_like"],
        )
    )
    print(f"报告：{out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
