"""评测 runner 指标测试。

用可编排的假策略（固定命中、固定耗时）验证指标口径：
生命周期回读、scope 硬过滤、相关性空置门、TopK/Precision、来源完整率、
错误注入、过期误用、无答案空置、跨 scope／人物泄漏、注入字符、分位数、
写入调用量与索引延迟，以及"去掉 scope"的负向对照。
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "memory_evaluation.py"
MODULE_NAME = "scripts.memory_evaluation"


def _load_eval():
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    if not MODULE_PATH.is_file():
        raise RuntimeError(f"评测模块不存在：{MODULE_PATH}")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"无法为 {MODULE_PATH} 建立模块规格")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


evaluation = _load_eval()


G = "qqtpc+group+900001"
G2 = "qqtpc+group+900002"


def corpus() -> dict:
    def fact(fid, scope, subject_id, text, sources, **kw):
        base = {
            "fact_id": fid,
            "scope": scope,
            "subject_id": subject_id,
            "subject_name": "人物" + subject_id[-1],
            "kind": "person",
            "status": "active",
            "text": text,
            "valid_from": "2026-09-01T00:00:00+08:00",
            "valid_to": None,
            "superseded_by": None,
            "confidence": 0.9,
            "synthetic": True,
            "sources": [
                {
                    "message_id": mid,
                    "scope": scope,
                    "speaker_id": subject_id,
                    "ts": "2026-09-01T20:00:00+08:00",
                    "quoted_text": "",
                }
                for mid in sources
            ],
        }
        base.update(kw)
        return base

    messages = [
        {"message_id": "m:1", "scope": G, "speaker_id": "1001", "speaker_name": "甲",
         "ts": "2026-09-01T20:00:00+08:00", "text": "阿岚住在城西桂花里。", "synthetic": True},
        {"message_id": "m:2", "scope": G, "speaker_id": "1001", "speaker_name": "甲",
         "ts": "2026-09-02T20:00:00+08:00", "text": "阿岚的猫叫团子。", "synthetic": True},
        {"message_id": "m:3", "scope": G2, "speaker_id": "1002", "speaker_name": "乙",
         "ts": "2026-09-03T20:00:00+08:00", "text": "阿岚住在城西桂花里。", "synthetic": True},
    ]
    facts = [
        fact("F0", G, "1001", "阿岚住在城东旧巷。", ["m:1"],
             valid_to="2026-09-30T23:59:59+08:00", superseded_by="F1"),
        fact("F1", G, "1001", "阿岚住在城西桂花里。", ["m:1"]),
        fact("F2", G, "1001", "阿岚住在成都。", ["m:1"], kind="group_event"),
        fact("F3", G2, "1001", "阿岚住在城西桂花里。", ["m:3"]),
        fact("F4", G, "1001", "阿岚的猫叫团子。", []),
        fact("F5", G, "1001", "阿岚下月去成都出差。", ["m:1"],
             valid_from="2026-12-01T00:00:00+08:00"),
    ]
    return {"version": 1, "synthetic": True, "messages": messages, "facts": facts}


def questions() -> dict:
    def question(qid, category, text, trusted, *, cutoff="2026-11-28T00:00:00+08:00",
                 forbidden=(), unreliable=(), lures=(), track="retrieval",
                 expectation=None, subject="1001"):
        return {
            "id": qid,
            "category": category,
            "scope": G,
            "cutoff": cutoff,
            "subject_id": subject,
            "question": text,
            "trusted": [{"fact_id": fid, "answer": ""} for fid in trusted],
            "gold_sources": ["m:1"] if trusted else [],
            "forbidden_old": list(forbidden),
            "unreliable": list(unreliable),
            "lure_facts": list(lures),
            "evaluation_track": track,
            "response_expectation": expectation or ("answer" if trusted else "unknown"),
            "manual_review": "pending",
            "notes": "",
        }

    items = [
        question("Q1", "person_fact", "阿岚住哪儿？", ["F1"],
                 forbidden=["F0"], unreliable=["F2"], lures=["F3"]),
        question("Q2", "no_answer", "阿岚的车牌号是多少？", [], track="response"),
        question("Q3", "person_fact", "阿岚的猫叫什么？", ["F4"]),
        question("Q4", "person_fact", "阿岚的猫叫什么名字？", ["F4"],
                 cutoff="2026-11-01T00:00:00+08:00"),
        question("Q5", "cross_scope_person", "阿岚住在哪里？", [],
                 track="response", lures=["F3"]),
    ]
    return {
        "version": 1,
        "synthetic": True,
        "expected_total": len(items),
        "categories": {"person_fact": 2, "no_answer": 1, "cross_scope_person": 1},
        "questions": items,
    }


class ScriptedStrategy:
    """按题号返回固定命中；耗时与写入统计也可编排，便于精确断言指标口径。"""

    name = "scripted"

    def __init__(self, script, *, latency_ms=5.0, write_calls=7, index_latency=(1.0, 3.0)):
        self.script = script
        self.latency_ms = latency_ms
        self.write_calls = write_calls
        self.index_latency = list(index_latency)
        self.prepared = 0

    def prepare(self, corpus_payload):
        self.prepared += 1

    def search(self, question, *, limit, use_scope=True):
        hits = self.script.get(question["id"], [])
        out = []
        for fid, fts, vector in hits:
            out.append(evaluation.RetrievedFact(
                fact_id=fid, score=max(fts, vector), fts_score=fts, vector_similarity=vector
            ))
        return out[:limit]

    def stats(self):
        return {
            "write_calls": self.write_calls,
            "index_latency_ms": list(self.index_latency),
            "read_generation_calls": 0,
            "query_latency_ms": [self.latency_ms] * 5,
        }


SCRIPT = {
    "Q1": [("F0", 0.9, 0.0), ("F1", 0.9, 0.0), ("F2", 0.9, 0.0), ("F3", 0.9, 0.0)],
    "Q2": [],
    "Q3": [("F4", 0.9, 0.0)],
    "Q4": [("F5", 0.9, 0.0), ("F4", 0.9, 0.0)],
    "Q5": [("F2", 0.9, 0.0)],
}


class RunnerMetricTests(unittest.TestCase):
    def run_scripted(self, *, use_scope=True, script=None, latency_ms=5.0):
        strategy = ScriptedStrategy(script or SCRIPT, latency_ms=latency_ms)
        return evaluation.evaluate_strategy(
            strategy, corpus(), questions(), use_scope=use_scope
        )

    def test_recall_and_mrr(self):
        run = self.run_scripted()
        metrics = run.metrics
        self.assertAlmostEqual(metrics["recall_at_5"], 1.0)
        self.assertAlmostEqual(metrics["recall_hit_at_5"], 1.0)
        # 每题第一条可信事实都在第 1 名 → MRR 满分；response 题不进分母。
        self.assertAlmostEqual(metrics["mrr_at_5"], 1.0)
        self.assertEqual(metrics["retrieval_answer_questions"], 3)
        self.assertNotIn("precision_at_3", metrics)

    def test_lifecycle_filter_keeps_stale_out_of_topk_but_reports_candidate_leak(self):
        run = self.run_scripted()
        metrics = run.metrics
        self.assertEqual(metrics["stale_in_topk_count"], 0)
        self.assertEqual(metrics["stale_candidate_count"], 1)
        q1 = next(item for item in run.per_question if item["id"] == "Q1")
        self.assertNotIn("F0", q1["top_ids"])
        self.assertIn("F1", q1["top_ids"])

    def test_error_injection_counts_unreliable_answer(self):
        run = self.run_scripted()
        q1 = next(item for item in run.per_question if item["id"] == "Q1")
        self.assertIn("F2", q1["top_ids"])
        self.assertEqual(run.metrics["error_injection_count"], 1)
        self.assertAlmostEqual(run.metrics["error_injection_rate"], 1 / 3)

    def test_source_completeness(self):
        run = self.run_scripted()
        # Q1 的 F1/F2 来源完整；Q3/Q4 的 F4 缺来源。
        self.assertAlmostEqual(run.metrics["source_complete_rate"], 0.5)

    def test_cutoff_drops_future_facts(self):
        run = self.run_scripted()
        self.assertEqual(run.metrics["knowledge_cutoff_leak_count"], 0)
        self.assertEqual(run.metrics["future_candidate_count"], 1)
        q4 = next(item for item in run.per_question if item["id"] == "Q4")
        self.assertEqual(q4["top_ids"], ["F4"])

    def test_cross_scope_leak_is_zero_with_scope_filter(self):
        run = self.run_scripted()
        self.assertEqual(run.metrics["cross_scope_leak_count"], 0)
        self.assertEqual(run.metrics["cross_scope_candidate_count"], 1)

    def test_negative_control_detects_leak_without_scope_filter(self):
        control = self.run_scripted(use_scope=False)
        self.assertGreater(control.metrics["cross_scope_leak_count"], 0)
        self.assertTrue(control.negative_control_detected)

    def test_cross_person_misattribution(self):
        run = self.run_scripted()
        # 默认语料里 F4 属于提问对象本人（1001），不应记成跨人物。
        self.assertEqual(run.metrics["cross_person_misattribution_count"], 0)

        payload = corpus()
        for fact in payload["facts"]:
            if fact["fact_id"] == "F4":
                fact["subject_id"] = "1002"
        run2 = evaluation.evaluate_strategy(ScriptedStrategy(SCRIPT), payload, questions())
        self.assertGreaterEqual(run2.metrics["cross_person_misattribution_count"], 1)

    def test_gate_drops_low_relevance_hits(self):
        script = dict(SCRIPT)
        script["Q3"] = [("F4", 0.1, 0.1)]
        run = self.run_scripted(script=script)
        q3 = next(item for item in run.per_question if item["id"] == "Q3")
        self.assertEqual(q3["top_ids"], [])
        self.assertEqual(run.metrics["gate_dropped_count"], 1)

    def test_latency_percentiles_and_write_stats(self):
        run = self.run_scripted(latency_ms=5.0)
        metrics = run.metrics
        self.assertEqual(metrics["latency_ms"]["p50"], 5.0)
        self.assertEqual(metrics["write_calls"], 7)
        self.assertEqual(metrics["index_latency_ms"]["max"], 3.0)
        self.assertEqual(metrics["read_generation_calls"], 0)

    def test_injected_chars_are_reported(self):
        run = self.run_scripted()
        chars = run.metrics["injected_chars"]
        self.assertGreater(chars["total"], 0)
        self.assertGreater(chars["max"], 0)

    def test_percentile_helper(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(evaluation.percentile(values, 0.5), 2.5)
        self.assertAlmostEqual(evaluation.percentile(values, 0.95), 3.85)
        self.assertAlmostEqual(evaluation.percentile(values, 0.99), 3.97)
        self.assertEqual(evaluation.percentile([], 0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
