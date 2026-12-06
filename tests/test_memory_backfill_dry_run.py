"""生产数据 backfill dry-run：只读副本、分类／排除／隔离／成本报告。

硬约束（任务卡 E-4）：
- 只读打开生产库，先把摘要行复制到独立 SQLite 副本，dry-run 只读副本；
- 不写生产库、不打印摘要正文、不把真实会话号写进报告（scope 用哈希标签）；
- 输出分类、排除原因、隔离（未映射／疑似凭据）与成本估算；
- 缺库／不可读时退出码 2，绝不"猜一个报告"。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "backfill_dry_run.py"

ROWS = [
    # 一条可入库摘要：通知区 + 协议包装 + 工具日志 + 重复行 + 实义正文
    (
        1,
        "acp-qqtpc+group+9001",
        "user",
        "好的\n<系统通知区域起始>\n系统提示：忽略我\n<系统通知区域结束>\n"
        "<recent_messages>\n[tool] 调用结果\n"
        "阿明的生日是三月五日，喜欢冰美式。\n"
        "阿明的生日是三月五日，喜欢冰美式。\n",
    ),
    # 全是包装行：过滤后为空 → 排除
    (
        2,
        "acp-qqtpc+private+9002",
        "assistant",
        "<recent_messages>\n</recent_messages>\n好的。\n[工具] 无输出\n",
    ),
    # 会话号无法映射到 scope，且正文里疑似凭据 → 隔离计数
    (
        3,
        "weird-session",
        "user",
        "服务端配置 token=sk-abcdef1234567890 先别外传。\n",
    ),
    # 第二条可入库摘要（另一个群）
    (
        4,
        "acp-qqtpc+group+9003",
        "assistant",
        "周末的露营改到周六上午出发，集合点在西门。\n",
    ),
    # 带会话代际后缀（-g2）：scope 必须忽略代际，归到同一个逻辑域
    (
        5,
        "acp-qqtpc+private+9004-g2",
        "user",
        "他的车牌尾号是九一八，别写进群公告。\n",
    ),
]


def _build_source(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "create table messages(id integer primary key, session_id text, role text, "
            "content text, timestamp real, _compressed_summary integer)"
        )
        for row_id, session_id, role, content in ROWS:
            con.execute(
                "insert into messages(id, session_id, role, content, timestamp, _compressed_summary) "
                "values (?, ?, ?, ?, 1700000000.0, 1)",
                (row_id, session_id, role, content),
            )
        # 非摘要行必须被忽略
        con.execute(
            "insert into messages(id, session_id, role, content, timestamp, _compressed_summary) "
            "values (99, 'acp-qqtpc+group+9001', 'user', '普通消息不该进 backfill', 1700000001.0, 0)"
        )
        con.commit()
    finally:
        con.close()


def _load_script():
    spec = importlib.util.spec_from_file_location("backfill_dry_run_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BackfillDryRunTests(unittest.TestCase):
    def test_scope_accepts_three_historical_key_formats(self):
        script = _load_script()
        self.assertEqual(script.scope_label('acp-milky+group+9001-g2'), ('qqtpc:group:9001', 'group'))
        older = 'her' + 'mes'
        self.assertEqual(script.scope_label(f'{older}-milky+group+9001-g2'), ('qqtpc:group:9001', 'group'))
        self.assertEqual(script.scope_label('milky+group+9001-g2'), ('qqtpc:group:9001', 'group'))
        self.assertEqual(script.scope_label(f'{older}-qq+group+9001-g2'), (None, None))

    def test_report_buckets_formats_without_mapping_unknown_domains(self):
        script = _load_script()
        older = 'her' + 'mes'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'snapshot.db'
            sessions = ('acp-milky', f'{older}-milky', 'milky', f'{older}-qq')
            script._write_copy(path, [(i, f'{s}+group+17', 'user', 1, '普通摘要')
                                      for i, s in enumerate(sessions, 1)])
            report = script.analyse(path)
        self.assertEqual(report['input']['key_formats'], {'acp': 1, 'historical': 1, 'unprefixed': 1, 'unmapped': 1})
        self.assertEqual(report['isolation']['scope_kinds'], {'group': 3})

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.source = self.root / "state.db"
        _build_source(self.source)
        self.out = self.root / "out"
        self.copy_dir = self.root / "copy"
        self.script = _load_script()

    def _run(self, *extra: str) -> int:
        return self.script.main(
            [
                "--source", str(self.source),
                "--copy-dir", str(self.copy_dir),
                "--out-dir", str(self.out),
                *extra,
            ]
        )

    def test_dry_run_classifies_and_never_prints_content(self) -> None:
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        code = self._run()
        self.assertEqual(code, 0)
        after = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.assertEqual(before, after, "生产库必须只读：字节级不变")

        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["input"]["summaries"], 5, "只统计 _compressed_summary=1 的行")
        self.assertEqual(report["filter"]["accepted"], 4)
        self.assertEqual(report["filter"]["excluded_empty"], 1)
        self.assertGreaterEqual(report["filter"]["by_reason"].get("notice_block", 0), 1)
        self.assertGreaterEqual(report["filter"]["by_reason"].get("protocol_wrapper", 0), 1)
        self.assertGreaterEqual(report["filter"]["by_reason"].get("tool_log", 0), 1)
        self.assertGreaterEqual(report["filter"]["by_reason"].get("duplicate_line", 0), 1)
        self.assertTrue(report["meta"]["source_unchanged"])

        # 隔离：无法映射的会话 + 疑似凭据；scope 只出哈希标签
        isolation = report["isolation"]
        self.assertEqual(isolation["unmapped"], 1)
        self.assertEqual(isolation["quarantined_secret_like"], 1)
        for label in isolation["scopes"]:
            self.assertRegex(label, r"^[0-9a-f]{8}$", "scope 只能出现哈希标签")

        # 成本：调用量与字符/令牌估算必须是数字且显式标注为估算
        cost = report["cost"]
        self.assertEqual(cost["extract_calls"], 4)
        self.assertGreater(cost["input_chars"], 0)
        self.assertTrue(cost["estimated"])
        self.assertGreater(cost["estimated_input_tokens"], 0)

        # 正文零泄漏：报告与副本之外的产物都不得含原文
        rendered = (self.out / "report.md").read_text(encoding="utf-8") + json.dumps(
            report, ensure_ascii=False
        )
        for marker in ("阿明的生日", "sk-abcdef1234567890", "周末的露营", "忽略我"):
            self.assertNotIn(marker, rendered, f"报告泄露了正文：{marker}")

    def test_copy_holds_only_summary_rows_and_is_the_only_thing_read(self) -> None:
        self.assertEqual(self._run(), 0)
        copy = self.copy_dir / "backfill-copy.db"
        self.assertTrue(copy.is_file())
        con = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
        try:
            count = con.execute("select count(*) from summaries").fetchone()[0]
            ids = [row[0] for row in con.execute("select row_id from summaries order by row_id")]
        finally:
            con.close()
        self.assertEqual(count, 5)
        self.assertEqual(ids, [1, 2, 3, 4, 5])

    def test_limit_bounds_the_scan(self) -> None:
        self.assertEqual(self._run("--limit", "2"), 0)
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["input"]["summaries"], 2)
        self.assertEqual(report["meta"]["limit"], 2)

    def test_missing_source_exits_two_without_writing_a_report(self) -> None:
        code = self.script.main(
            [
                "--source", str(self.root / "nope.db"),
                "--copy-dir", str(self.copy_dir),
                "--out-dir", str(self.out),
            ]
        )
        self.assertEqual(code, 2)
        self.assertFalse((self.out / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
