"""离线回填入口：dry-run 零写入、apply 需确认、试点窗口上限与失败如实上报。

全部使用合成 SQLite 与注入的假抽取／嵌入／索引；不连生产库、不打模型、不建真索引。
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sqlite3
import socket
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "backfill_qq_history.py"

from nonebot_plugin_harness_acp.memory.extract import ExtractUnavailable  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import JobKind  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

OWNER = "9001"
OTHER_OWNER = "9002"

LEDGER_SCHEMA = """
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    adapter TEXT NOT NULL,
    group_id TEXT,
    user_id TEXT NOT NULL,
    nickname TEXT NOT NULL,
    content TEXT NOT NULL,
    is_bot INTEGER NOT NULL,
    reply_to_ts INTEGER,
    qq_message_id TEXT,
    private_owner_id TEXT,
    at_ids TEXT,
    reply_to_msg_id INTEGER,
    quote_prefix_len INTEGER
);
CREATE TABLE message_images (
    message_id INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    url TEXT NOT NULL,
    sha256 TEXT,
    mime_type TEXT,
    kind TEXT NOT NULL DEFAULT 'image',
    PRIMARY KEY (message_id, idx)
);
"""

ROWS = [
    (10, "onebotv11", None, "9001", 0, OWNER, "哨兵甲：窗口一的第一行"),
    (11, "milky", None, "5555", 1, OWNER, "哨兵乙：窗口一的第二行"),
    (12, "onebotv11", None, "9002", 0, OTHER_OWNER, "别人的私聊不应入库"),
    (15, "milky", None, "9001", 0, OWNER, "哨兵丙：窗口二的第一行"),
    (16, "onebotv12", None, "9001", 1, OWNER, "哨兵丁：窗口二的第二行"),
]


def load_script():
    spec = importlib.util.spec_from_file_location("backfill_qq_history", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_ledger(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(LEDGER_SCHEMA)
        con.executemany(
            "INSERT INTO messages(id, ts, adapter, group_id, user_id, nickname, content, "
            "is_bot, private_owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (mid, 1_700_000_000_000 + mid, adapter, group_id, user_id, "nick", content,
                 is_bot, owner)
                for mid, adapter, group_id, user_id, is_bot, owner, content in ROWS
            ],
        )
        con.commit()
    finally:
        con.close()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(128 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FixedEmbedding:
    dim = 4

    async def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        return None


class FailingEmbedding(FixedEmbedding):
    async def embed(self, texts):
        raise RuntimeError("embedding backend down")


class FakeIndex:
    """只记录调用，不落任何真实向量。"""

    def __init__(self) -> None:
        self.points: dict[str, list[float]] = {}
        self.closed = False

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.fingerprint = str(fingerprint)
        self.size = int(vector_size)

    def upsert(self, fact, vector) -> None:
        self.points[str(fact["fact_id"])] = list(vector)

    def delete(self, fact_id: str) -> None:
        self.points.pop(str(fact_id), None)

    def search(self, scope, vector, *, limit=8, min_score=0.0, subject_id=None):
        return []

    @property
    def active_collection(self) -> str:
        return "fake-generation-1"

    def close(self) -> None:
        self.closed = True


class CitesFirstMessage:
    """按窗口正文里第一个可引用的 m:id 造一条合法事实（来源真实存在）。"""

    def __init__(self, text: str = "合成事实") -> None:
        self.text = text
        self.calls: list[str] = []

    async def extract(self, *, summary: str, scope: str):
        self.calls.append(summary)
        for line in summary.splitlines():
            if line.startswith("m:"):
                message_id = line.split(" ", 1)[0]
                return {
                    "facts": [
                        {
                            "text": f"{self.text} {message_id}",
                            "kind": "person",
                            "subject_id": None,
                            "confidence": 0.9,
                            "sources": [message_id],
                        }
                    ]
                }
        return {"facts": []}


class CitesForeignMessage:
    """故意引用别人的 m:id：来源目录必须把它挡在外面。"""

    def __init__(self, message_id: str) -> None:
        self.message_id = message_id

    async def extract(self, *, summary: str, scope: str):
        return {
            "facts": [
                {
                    "text": "跨域事实",
                    "kind": "person",
                    "subject_id": None,
                    "confidence": 0.9,
                    "sources": [self.message_id],
                }
            ]
        }


class FailingExtractor:
    def __init__(self, code: str = "extractor_unavailable") -> None:
        self.code = code

    async def extract(self, *, summary: str, scope: str):
        raise ExtractUnavailable(self.code)


def args_for(module, path: Path, **overrides):
    argv = ["--source-db", str(path), "--owner", OWNER, "--adapter", "onebotv11",
            "--adapter", "milky", "--adapter", "onebotv12",
            "--window-rows", "2", "--window-chars", "6000"]
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value in (False, None):
            continue
        else:
            argv.extend([flag, str(value)])
    return module.build_parser().parse_args(argv)


class DryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_script()

    def test_dry_run_writes_neither_source_nor_target(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "memory" / "long_term"
            before = file_sha256(path)
            args = args_for(self.module, path, data_dir=target)
            report = self.module.dry_run(args)
            self.assertEqual(report["mode"], "dry-run")
            self.assertFalse(report["wrote_source"])
            self.assertFalse(report["wrote_target"])
            self.assertTrue(report["source"]["unchanged"])
            self.assertEqual(report["total"]["windows"], 2)
            self.assertEqual(report["total"]["rows"], 4)
            self.assertEqual(report["total"]["by_adapter"],
                             {"milky": 2, "onebotv11": 1, "onebotv12": 1})
            self.assertIsNone(report["cursor_before"])
            self.assertEqual(report["remaining"]["windows"], 2)
            self.assertEqual(file_sha256(path), before)
            self.assertFalse(target.exists())
            self.assertNotIn(OWNER, json.dumps(report, ensure_ascii=False))
            self.assertNotIn("哨兵", json.dumps(report, ensure_ascii=False))

    def test_dry_run_reads_the_existing_cursor_without_writing_the_target(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            data_dir = Path(tmp) / "long_term"
            data_dir.mkdir()
            args = args_for(self.module, path, data_dir=data_dir)
            source = self.module._build_source(args)
            try:
                session_id = source.session_id
                scope = source.logical_scope
            finally:
                source.close()
            store = MemoryStore(data_dir / "facts.db")
            try:
                store.record_summary(session_id, 11, logical_scope=scope, content="已入库的一窗")
            finally:
                store.close()
            before = file_sha256(data_dir / "facts.db")
            report = self.module.dry_run(args)
            self.assertEqual(report["session_id"], session_id)
            self.assertEqual(report["cursor_before"], 11)
            self.assertEqual(report["remaining"]["windows"], 1)
            self.assertEqual(report["remaining"]["rows"], 2)
            self.assertEqual(file_sha256(data_dir / "facts.db"), before)

    def test_missing_ledger_exits_with_three(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = self.module.main([
                "--source-db", "/nonexistent/missing.db", "--owner", OWNER,
            ])
        self.assertEqual(code, 3)
        self.assertIn("ledger_unavailable", err.getvalue())

    def test_cli_prints_a_summary_without_message_text(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = self.module.main(["--source-db", str(path), "--owner", OWNER])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("回填 dry-run", text)
            self.assertNotIn("哨兵", text)
            self.assertNotIn(OWNER, text)


class ApplyGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_script()

    def test_apply_without_yes_is_refused_and_writes_nothing(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            args = args_for(self.module, path, data_dir=target, apply=True)
            with self.assertRaises(self.module.BackfillRefused) as caught:
                self.module.apply(args)
            self.assertEqual(caught.exception.code, "confirmation_required")
            self.assertFalse(target.exists())

    def test_apply_without_data_dir_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            args = args_for(self.module, path, apply=True, yes=True)
            with self.assertRaises(self.module.BackfillRefused) as caught:
                self.module.apply(args)
            self.assertEqual(caught.exception.code, "data_dir_required")

    def test_apply_refuses_when_the_memory_dir_is_held_by_a_live_service(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            target.mkdir()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server.bind(str(target / "admin.sock"))
                server.listen(1)
                args = args_for(self.module, path, data_dir=target, apply=True, yes=True)
                with self.assertRaises(self.module.BackfillRefused) as caught:
                    self.module.apply(args)
                self.assertEqual(caught.exception.code, "target_busy")
            finally:
                server.close()
            self.assertFalse((target / "facts.db").exists())

    def test_lock_file_prevents_a_second_writer(self) -> None:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "long_term"
            target.mkdir()
            lock = self.module.acquire_lock(target)
            try:
                with self.assertRaises(self.module.BackfillRefused) as caught:
                    self.module.acquire_lock(target)
                self.assertEqual(caught.exception.code, "target_locked")
            finally:
                lock.release()
            self.assertFalse((target / ".backfill-qq.lock").exists())

    def test_cli_reports_refusal_with_exit_two(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = self.module.main([
                    "--source-db", str(path), "--owner", OWNER, "--apply",
                    "--data-dir", str(Path(tmp) / "long_term"),
                ])
            self.assertEqual(code, 2)
            self.assertIn("confirmation_required", err.getvalue())


class ApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_script()

    def _apply(self, path: Path, target: Path, **kwargs):
        overrides = kwargs.pop("args", {})
        args = args_for(self.module, path, data_dir=target, apply=True, yes=True, **overrides)
        return self.module.apply(
            args,
            embedding=kwargs.pop("embedding", FixedEmbedding()),
            index=kwargs.pop("index", FakeIndex()),
            extractor=kwargs.pop("extractor", CitesFirstMessage()),
            **kwargs,
        )

    def test_pilot_processes_only_the_requested_number_of_windows(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            index = FakeIndex()
            report = self._apply(path, target, args={"max_windows": 1}, index=index)
            self.assertEqual(report["mode"], "apply")
            self.assertEqual(report["windows_processed"], 1)
            self.assertEqual(report["summaries"]["created"], 1)
            self.assertEqual(report["summaries"]["total"], 1)
            self.assertEqual(report["cursor_after"]["last_row_id"], 11)
            self.assertEqual(report["facts"]["active"], 1)
            self.assertEqual(report["facts"]["indexed"], 1)
            self.assertEqual(len(index.points), 1)
            store = MemoryStore(target / "facts.db")
            try:
                self.assertIsNone(store.get_summary_by_target(report["session_id"] + "#16"))
            finally:
                store.close()
            self.assertFalse((target / ".backfill-qq.lock").exists())

    def test_second_pilot_run_resumes_from_the_cursor_without_duplicates(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            first = self._apply(path, target, args={"max_windows": 1})
            second = self._apply(path, target, args={"max_windows": 1})
            self.assertEqual(first["windows_processed"], 1)
            self.assertEqual(second["windows_processed"], 1)
            self.assertEqual(second["summaries"]["created"], 1)
            self.assertEqual(second["summaries"]["total"], 2)
            self.assertEqual(second["cursor_after"]["last_row_id"], 16)
            self.assertEqual(second["facts"]["active"], 2)

    def test_full_replay_reports_duplicates_and_adds_no_facts(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            first = self._apply(path, target)
            second = self._apply(path, target)
            self.assertEqual(first["windows_processed"], 2)
            self.assertEqual(second["windows_processed"], 0)
            self.assertEqual(second["summaries"]["total"], 2)
            self.assertEqual(second["facts"]["active"], first["facts"]["active"])
            self.assertEqual(second["jobs"]["by_status"], {"done": first["jobs"]["total"]})

    def test_extract_failure_is_reported_and_the_summary_stays_retryable(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            report = self._apply(
                path, target, args={"max_windows": 1}, extractor=FailingExtractor()
            )
            self.assertEqual(report["summaries"]["by_status"].get("failed"), 1)
            self.assertEqual(
                report["jobs"]["failure_codes"].get("extractor_unavailable"), 1
            )
            # 失败任务沿用既有退避：仍 pending（不是 dead），下一次运行会再试。
            self.assertEqual(report["jobs"]["by_status"].get("pending"), 1)
            self.assertEqual(report["facts"]["active"], 0)

    def test_embed_failure_is_reported_and_nothing_is_claimed_indexed(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            report = self._apply(
                path, target, args={"max_windows": 1}, embedding=FailingEmbedding()
            )
            self.assertEqual(report["facts"]["active"], 1)
            self.assertEqual(report["facts"]["indexed"], 0)
            codes = report["jobs"]["failure_codes"]
            self.assertTrue(any("RuntimeError" in code for code in codes), codes)

    def test_foreign_source_reference_is_isolated(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            report = self._apply(
                path, target, args={"max_windows": 1},
                extractor=CitesForeignMessage("m:12"),
            )
            self.assertEqual(report["facts"]["active"], 0)
            self.assertGreaterEqual(report["facts"]["quarantined"], 1)
            store = MemoryStore(target / "facts.db")
            try:
                for fact in store.iter_facts():
                    for source in store.sources_for(fact.fact_id):
                        self.assertNotEqual(source.message_id, "m:12")
            finally:
                store.close()

    def test_report_never_contains_message_text_or_the_raw_owner(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            report = self._apply(path, target)
            payload = json.dumps(report, ensure_ascii=False)
            self.assertNotIn("哨兵", payload)
            self.assertNotIn(OWNER, payload)
            self.assertNotIn("别人的私聊", payload)

    def test_apply_writes_summaries_jobs_and_cursor_only(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"
            self._apply(path, target)
            store = MemoryStore(target / "facts.db")
            store.close()
            con = sqlite3.connect(target / "facts.db")
            try:
                tables = {
                    row[0] for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            finally:
                con.close()
            self.assertEqual(
                tables,
                {
                    "schema_meta", "compaction_summaries", "facts", "fact_sources",
                    "write_jobs", "ingestion_cursors", "facts_fts", "facts_fts_data",
                    "facts_fts_idx", "facts_fts_docsize", "facts_fts_config",
                    "facts_fts_content", "sqlite_sequence",
                },
            )
            store = MemoryStore(target / "facts.db")
            try:
                kinds = {job.kind for job in store.list_jobs()}
            finally:
                store.close()
            self.assertEqual(kinds, {JobKind.EXTRACT, JobKind.EMBED})


class RunnerWiringTests(unittest.TestCase):
    """``--apply`` 必须把“工厂”交给 MemoryService，而不是先跑一次的 runner。"""

    def setUp(self) -> None:
        self.module = load_script()

    def test_default_runner_factory_returns_a_factory(self) -> None:
        import types
        from unittest import mock

        events: list[str] = []

        def init() -> None:
            events.append("init")

        def get_driver():
            raise ValueError("not initialized")

        def build_extract_runner(*, model: str = "", timeout: float = 45.0):
            events.append(f"build:{model}:{timeout}")
            return lambda prompt: prompt

        fake_nonebot = types.SimpleNamespace(init=init, get_driver=get_driver)
        extract_module = types.SimpleNamespace(build_extract_runner=build_extract_runner)
        config_module = types.SimpleNamespace(
            plugin_config=types.SimpleNamespace(agent_acp_backend="standard_stdio")
        )
        with mock.patch.dict(
            sys.modules,
            {"nonebot": fake_nonebot,
             "nonebot_plugin_harness_acp.config": config_module,
             "nonebot_plugin_harness_acp.memory.extract": extract_module},
        ):
            factory = self.module._default_runner_factory()
            self.assertEqual(events, ["init"])  # 只装配配置，不预先跑抽取
            self.assertIs(factory, build_extract_runner)
            runner = factory(model="m-1", timeout=7.0)
            self.assertEqual(events[-1], "build:m-1:7.0")
            self.assertTrue(callable(runner))

    def test_agy_backend_uses_the_production_runner_verbatim(self) -> None:
        """AGY 抽取与其它后端同一条 runner：不加 § 信封、不额外剥壳。"""
        import asyncio as aio
        import types
        from unittest import mock

        seen: list[str] = []

        def build_extract_runner(*, model: str = "", timeout: float = 45.0):
            async def run(prompt: str) -> str:
                seen.append(prompt)
                return '{"facts": []}'

            return run

        fake_nonebot = types.SimpleNamespace(
            init=lambda: None, get_driver=lambda: object()
        )
        extract_module = types.SimpleNamespace(build_extract_runner=build_extract_runner)
        config_module = types.SimpleNamespace(
            plugin_config=types.SimpleNamespace(agent_acp_backend="agy_stdio")
        )
        with mock.patch.dict(
            sys.modules,
            {"nonebot": fake_nonebot,
             "nonebot_plugin_harness_acp.config": config_module,
             "nonebot_plugin_harness_acp.memory.extract": extract_module},
        ):
            factory = self.module._default_runner_factory()
            self.assertIs(factory, build_extract_runner)
            runner = factory(model="", timeout=5.0)
            payload = aio.run(runner("原始提示词"))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0], "原始提示词")  # 提示词原样，不追加 § 输出要求
        self.assertEqual(payload, '{"facts": []}')  # 回复原样，不剥壳

    def test_section_envelope_workaround_is_gone(self) -> None:
        """旧 text_units 的临时绕行不得固化成生产契约。"""
        self.assertFalse(hasattr(self.module, "ENVELOPE_INSTRUCTION"))
        self.assertFalse(hasattr(self.module, "_unwrap_envelope"))

    def test_apply_passes_a_keyword_factory_to_the_service(self) -> None:
        """注入 extractor 时不构造 runner；未注入时必须把工厂交给 start()。"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            target = Path(tmp) / "long_term"

            def factory(*, model: str = "", timeout: float = 45.0):
                raise AssertionError("注入 extractor 时不应构造 runner")

            args = args_for(
                self.module, path, data_dir=target, apply=True, yes=True, max_windows=1
            )
            report = self.module.apply(
                args,
                embedding=FixedEmbedding(),
                index=FakeIndex(),
                extractor=CitesFirstMessage(),
                runner_factory=factory,
            )
            self.assertEqual(report["windows_processed"], 1)


if __name__ == "__main__":
    unittest.main()
