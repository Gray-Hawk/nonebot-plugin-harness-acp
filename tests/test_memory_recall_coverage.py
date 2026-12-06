"""中文相关性覆盖口径：线上召回与评测 runner 必须同一条（长期记忆 F #2）。

背景：``memory/recall.py`` 曾按空白分词算覆盖率，整句中文查询只有一个 token，
覆盖率非 0 即 1，FTS 修复后候选变多却全被覆盖门误杀。现在两边共用
``memory/query.py::coverage``（字符二元组），这里锁住"口径一致"与"硬反例仍被拦"。
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECALL_PATH = ROOT / "nonebot_plugin_harness_acp" / "memory" / "recall.py"
EVAL_PATH = ROOT / "scripts" / "memory_evaluation.py"
QUERY_PATH = ROOT / "nonebot_plugin_harness_acp" / "memory" / "query.py"
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


recall_mod = _load("nph_eval_recall_coverage", RECALL_PATH)
eval_mod = _load("nph_eval_evaluation_coverage", EVAL_PATH)
query_mod = _load("nph_eval_query_coverage", QUERY_PATH)

SourceRecord = recall_mod.SourceRecord
FactRecord = recall_mod.FactRecord
VectorHit = recall_mod.VectorHit
FtsHit = recall_mod.FtsHit
RecallPolicy = recall_mod.RecallPolicy
recall = recall_mod.recall

SCOPE = "group:100"


def fact(fact_id: str, text: str):
    return FactRecord(
        fact_id=fact_id,
        scope=SCOPE,
        text=text,
        subject_name="阿明",
        subject_id="u1",
        sources=(SourceRecord(message_id="m:1", scope=SCOPE, source_ts="2026-11-20 10:00"),),
        kind="person_fact",
        valid_from="2026-11-20",
        indexed_at="2026-11-20T10:05:00+08:00",
    )


def _policy() -> RecallPolicy:
    return RecallPolicy(
        top_k=5,
        char_budget=2000,
        vector_floor=0.35,
        fts_strong_score=0.5,
        fts_lexical_strong=0.5,
    )


def _run(query: str, text: str, *, fts: float = 0.8, vector: float = 0.10):
    return recall(
        query,
        scope=SCOPE,
        facts={"a": fact("a", text)},
        vector_hits=[VectorHit("a", vector)],
        fts_hits=[FtsHit("a", fts)],
        policy=_policy(),
        now=NOW,
    )


CASES = (
    ("山茶花用的服务端版本是什么？", "山茶花那边的 MC 服务端是 1.21.1"),
    ("萝布在机场高速一般开多少？", "萝布说他在限速一百的机场高速上一般开 80"),
    ("群主的生日是哪天", "阿明喜欢喝冰美式加双份浓缩"),
    ("云厂商是哪家", "今天群里讨论了新番更新"),
    ("服务端是 1.21.1 吗", "服务端是 1.21.1"),
    ("MC 模组怎么装", "MC 模组更新了，Discord 频道里贴了公告"),
)


class RecallCoverageAlignmentTests(unittest.TestCase):
    def test_whole_sentence_chinese_fts_hit_passes_the_gate(self) -> None:
        # 修复前按空白分词：整句只有一个 token，"覆盖率"恒为 0/1，这条被误杀。
        result = _run("山茶花用的服务端版本是什么？", "山茶花那边的服务端版本是 1.21.1")
        self.assertEqual(result.reason, "ok", f"整句中文覆盖率不该是 0：{result.dropped}")
        self.assertEqual([item.fact_id for item in result.facts], ["a"])

    def test_chinese_paraphrase_below_coverage_floor_stays_out(self) -> None:
        """覆盖率真的不足时仍然拦下：门没有被这次对齐悄悄放宽。"""
        result = _run("山茶花用的服务端版本是什么？", "山茶花那边的 MC 服务端是 1.21.1", fts=0.9)
        self.assertEqual(result.facts, ())

    def test_unrelated_whole_sentence_probe_stays_empty(self) -> None:
        result = _run("群主的生日是哪天", "阿明喜欢喝冰美式加双份浓缩", fts=0.95)
        self.assertEqual(result.facts, ())
        self.assertEqual(result.reason, "below_relevance_floor")

    def test_coverage_gate_decision_matches_the_eval_runner(self) -> None:
        for query, text in CASES:
            with self.subTest(query=query):
                hit = eval_mod.RetrievedFact(
                    fact_id="a", score=0.8, fts_score=0.8, vector_similarity=0.10
                )
                expected = eval_mod._passes_gate(
                    hit,
                    text,
                    query,
                    eval_mod.EvalPolicy(
                        top_k=5,
                        char_budget=2000,
                        vector_floor=0.35,
                        fts_min_score=0.5,
                        fts_min_coverage=0.5,
                    ),
                )
                result = _run(query, text)
                self.assertEqual(bool(result.facts), expected)
                self.assertEqual(
                    query_mod.coverage(query, text),
                    eval_mod._coverage(query, text),
                    "覆盖率必须是同一个函数",
                )

    def test_punctuation_only_query_never_passes_the_gate(self) -> None:
        result = recall_mod.recall(
            "？？。",
            scope=SCOPE,
            facts={"a": fact("a", "阿明喜欢喝冰美式")},
            vector_hits=[VectorHit("a", 0.10)],
            fts_hits=[FtsHit("a", 0.95)],
            policy=_policy(),
            now=NOW,
        )
        self.assertEqual(result.facts, ())


if __name__ == "__main__":
    unittest.main()
