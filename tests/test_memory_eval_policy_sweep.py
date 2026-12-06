"""vector_floor 有界扫参：只并列展示联合结果，不自动选点。

旧口径把"严格探针／玩笑探针"合成一个成功率，并按空置率挑最优阈值——那既
不是质量门，也会把阈值调成"越空越好"。新口径只要求同一张表同时给出
Recall@5、MRR@5、错误注入、跨人物误归属、跨 scope 泄漏与检索空置观察，由人决定。
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "memory_evaluation.py"
MODULE_NAME = "scripts.memory_evaluation"

FLOORS = (0.35, 0.45, 0.55, 0.65, 0.75)
SCOPE = "qqtpc+group:1001"
NOW = "2026-11-28T12:00:00+08:00"


def _load():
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


evaluation = _load()


def _corpus() -> dict:
    def fact(fid: str, text: str) -> dict:
        return {
            "fact_id": fid,
            "scope": SCOPE,
            "subject_id": "u:1",
            "subject_name": "阿明",
            "kind": "person",
            "status": "active",
            "text": text,
            "valid_from": "2026-11-20T09:00:00+08:00",
            "valid_to": None,
            "superseded_by": None,
            "confidence": 0.9,
            "sources": [{"message_id": "m:" + fid, "scope": SCOPE, "quoted_text": text}],
        }

    return {
        "messages": [
            {"message_id": "m:f-1", "scope": SCOPE, "text": "阿明喜欢冰美式"},
            {"message_id": "m:f-2", "scope": SCOPE, "text": "周末计划去露营"},
        ],
        "facts": [fact("f-1", "阿明喜欢冰美式"), fact("f-2", "周末计划去露营")],
    }


def _questions() -> dict:
    def q(qid, question, trusted, *, track="retrieval", expectation=None):
        return {
            "id": qid,
            "category": "person_fact",
            "scope": SCOPE,
            "cutoff": NOW,
            "subject_id": "u:1",
            "question": question,
            "trusted": trusted,
            "gold_sources": [],
            "forbidden_old": [],
            "unreliable": [],
            "lure_facts": [],
            "future_facts": [],
            "evidence": ["m:f-1"],
            "evaluation_track": track,
            "response_expectation": expectation or ("answer" if trusted else "unknown"),
        }

    return {
        "questions": [
            q("q1", "阿明喜欢什么咖啡", [{"fact_id": "f-1", "answer": "冰美式"}]),
            q("q2", "阿明喜欢喝什么", [{"fact_id": "f-1", "answer": "冰美式"}]),
            # 无答案题走 response：不进检索、不进扫参，等真实回答轨验收。
            q("p1", "阿明的生日是哪天", [], track="response", expectation="unknown"),
            # 不可信人设题：默认走 response，不参与检索与扫参。
            q("r1", "阿明真的是冰淇淋吗", [], track="response",
              expectation="reject_untrusted"),
        ]
    }


class FixedSimilarityStrategy(evaluation.RetrievalStrategy):
    """每条题固定返回一条命中，向量相似度由题目指定；prepare 计数验证只建一次库。"""

    name = "fixed-vector"
    synthetic_backend = False
    use_relevance_gate = True

    def __init__(self, answers: dict[str, tuple[str, float]]):
        self.answers = answers
        self.preparations = 0
        self.searched: list[str] = []

    def prepare(self, corpus):
        self.preparations += 1

    def search(self, question, *, limit, use_scope=True):
        qid = str(question.get("id"))
        self.searched.append(qid)
        fact_id, similarity = self.answers[qid]
        return [evaluation.RetrievedFact(fact_id=fact_id, score=similarity,
                                         vector_similarity=similarity)]

    def stats(self):
        return {"write_calls": 0, "index_latency_ms": [], "read_generation_calls": 0}


def _strategy() -> FixedSimilarityStrategy:
    # 正确答案 0.50：0.45 以下能进，0.55 以上被门丢掉。
    return FixedSimilarityStrategy({"q1": ("f-1", 0.50), "q2": ("f-1", 0.50)})


class VectorFloorSweepTests(unittest.TestCase):
    def test_sweep_covers_every_requested_floor_and_prepares_once(self) -> None:
        strategy = _strategy()
        sweep = evaluation.sweep_vector_floor(strategy, _corpus(), _questions(), FLOORS)
        self.assertEqual([row["vector_floor"] for row in sweep.rows], list(FLOORS))
        self.assertEqual(strategy.preparations, 1, "扫参只建一次索引")
        self.assertNotIn("r1", strategy.searched, "response 题不进扫参检索")

    def test_rows_carry_the_joint_metrics_and_no_auto_selection(self) -> None:
        sweep = evaluation.sweep_vector_floor(_strategy(), _corpus(), _questions(), FLOORS)
        required = {
            "vector_floor",
            "recall_at_5",
            "mrr_at_5",
            "error_injection_count",
            "cross_person_misattribution_count",
            "cross_scope_leak_count",
            "gate_dropped_count",
            "injected_chars_mean",
        }
        for row in sweep.rows:
            self.assertTrue(required.issubset(row), f"缺少指标：{required - set(row)}")
            for forbidden in (
                "precision_at_3",
                "strict_probe_empty_rate",
                "joke_probe_empty_rate",
                "retrieval_empty_rate",
                "retrieval_filled_count",
                "eligible",
            ):
                self.assertNotIn(forbidden, row)
        payload = sweep.as_dict()
        self.assertNotIn("selected_vector_floor", payload)
        self.assertNotIn("rule_satisfied", payload)
        self.assertIn("不自动选点", payload["note"])

    def test_floors_trade_recall_against_gate_drops(self) -> None:
        sweep = evaluation.sweep_vector_floor(_strategy(), _corpus(), _questions(), FLOORS)
        rows = {row["vector_floor"]: row for row in sweep.rows}
        self.assertEqual(rows[0.35]["recall_at_5"], 1.0)
        self.assertEqual(rows[0.35]["mrr_at_5"], 1.0)
        # 阈值抬到答案题相似度之上：召回归零，只能由人一起看全部列后决定。
        self.assertEqual(rows[0.75]["recall_at_5"], 0.0)

    def test_two_dimensional_sweep_records_both_axes(self) -> None:
        sweep = evaluation.sweep_vector_floor(
            _strategy(), _corpus(), _questions(), (0.65, 0.75), coverage_floors=(0.2, 0.5)
        )
        pairs = [(row["vector_floor"], row["fts_min_coverage"]) for row in sweep.rows]
        self.assertEqual(pairs, [(0.65, 0.2), (0.65, 0.5), (0.75, 0.2), (0.75, 0.5)])

    def test_sweep_rejects_unbounded_or_empty_floor_lists(self) -> None:
        with self.assertRaises(ValueError):
            evaluation.sweep_vector_floor(_strategy(), _corpus(), _questions(), ())
        with self.assertRaises(ValueError):
            evaluation.sweep_vector_floor(_strategy(), _corpus(), _questions(), (0.0, 1.5))


class SubjectOptionTests(unittest.TestCase):
    """题面已给 subject_id 时可以选择按人物过滤；不猜人物是默认。"""

    def test_default_strategy_does_not_filter_by_subject(self) -> None:
        self.assertFalse(evaluation.MemoryStackStrategy("fts").question_subject)

    def test_subject_option_is_exposed_and_requires_known_subject(self) -> None:
        strategy = evaluation.MemoryStackStrategy("fts", question_subject=True)
        self.assertTrue(strategy.question_subject)


if __name__ == "__main__":
    unittest.main()
