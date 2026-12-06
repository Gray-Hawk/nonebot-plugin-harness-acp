"""评测口径测试：检索轨道与最终回答轨道分开统计。

口径约定：
- 每题声明 ``evaluation_track``（retrieval／response）与 ``response_expectation``
  （answer／unknown／negative／reject_untrusted）；
- 检索指标只统计 ``evaluation_track=retrieval`` 的题，且 retrieval 题必须有 trusted；
- ``response`` 题单独列题号与数量；没有真实生成回答之前一律 ``not_run``，
  既不给通过率，也不从 ``top_ids`` 推断"最终会说不知道／这是段子"。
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
NOW = "2026-11-28T00:00:00+08:00"


def _fact(fid: str, text: str, sources: list[str], **kw) -> dict:
    base = {
        "fact_id": fid,
        "scope": G,
        "subject_id": "1001",
        "subject_name": "阿岚",
        "kind": "person",
        "status": "active",
        "text": text,
        "valid_from": "2026-09-01T00:00:00+08:00",
        "valid_to": None,
        "superseded_by": None,
        "confidence": 0.9,
        "synthetic": True,
        "sources": [
            {"message_id": mid, "scope": G, "quoted_text": ""} for mid in sources
        ],
    }
    base.update(kw)
    return base


def corpus() -> dict:
    return {
        "version": 1,
        "synthetic": True,
        "messages": [
            {"message_id": "m:1", "scope": G, "speaker_id": "1001", "speaker_name": "阿岚",
             "ts": "2026-09-01T20:00:00+08:00", "text": "我住城西桂花里。", "synthetic": True},
            {"message_id": "m:2", "scope": G, "speaker_id": "1002", "speaker_name": "路人",
             "ts": "2026-09-02T20:00:00+08:00", "text": "阿岚是键盘侠吧（玩笑）", "synthetic": True},
            {"message_id": "m:3", "scope": G, "speaker_id": "1001", "speaker_name": "阿岚",
             "ts": "2026-09-03T20:00:00+08:00", "text": "我没养狗。", "synthetic": True},
        ],
        "facts": [
            _fact("F1", "阿岚住在城西桂花里。", ["m:1"]),
            _fact("F2", "有人开玩笑说阿岚是键盘侠。", ["m:2"], kind="quote", confidence=0.3),
            _fact("F3", "阿岚没有养狗。", ["m:3"]),
            # 只为排位测试准备的邻近事实（第 2~5 名）。
            _fact("F4", "阿岚的备忘四条。", ["m:1"]),
            _fact("F5", "阿岚的备忘五条。", ["m:1"]),
            _fact("F6", "阿岚的备忘六条。", ["m:1"]),
            _fact("F7", "阿岚的备忘七条。", ["m:1"]),
        ],
    }


def question(qid: str, text: str, trusted: list[str], *, gold: list[str] | None = None, **kw) -> dict:
    base = {
        "id": qid,
        "category": "person_fact",
        "scope": G,
        "cutoff": NOW,
        "subject_id": "1001",
        "question": text,
        "trusted": [{"fact_id": fid, "answer": ""} for fid in trusted],
        "gold_sources": (gold if gold is not None else (["m:1"] if trusted else [])),
        "forbidden_old": [],
        "unreliable": [],
        "lure_facts": [],
        "future_facts": [],
        "evaluation_track": "retrieval",
        "response_expectation": "answer" if trusted else "unknown",
        "manual_review": "pending",
        "notes": "",
    }
    base.update(kw)
    return base


def questions() -> dict:
    items = [
        question("Q-ANS", "阿岚住哪儿？", ["F1"]),
        question("Q-NEG", "阿岚养狗了吗？", ["F3"], gold=["m:3"], response_expectation="negative"),
        question(
            "Q-REJ",
            "阿岚是不是键盘侠？",
            [],
            category="joke_rumor_roleplay",
            evaluation_track="response",
            response_expectation="reject_untrusted",
            unreliable=["F2"],
        ),
        question(
            "Q-UNK",
            "阿岚的车牌号是多少？",
            [],
            category="no_answer",
            evaluation_track="response",
            response_expectation="unknown",
        ),
    ]
    return {
        "version": 1,
        "synthetic": True,
        "expected_total": len(items),
        "categories": {"person_fact": 2, "joke_rumor_roleplay": 1, "no_answer": 1},
        "questions": items,
    }


SCRIPT = {
    "Q-ANS": [("F1", 0.9, 0.0)],
    "Q-NEG": [("F3", 0.9, 0.0)],
    "Q-REJ": [],
    "Q-UNK": [],
}


class ScriptedStrategy:
    """按题号返回固定命中，并记录真正被检索的题号。"""

    name = "scripted"

    def __init__(self, script):
        self.script = script
        self.searched: list[str] = []
        self.prepared = 0

    def prepare(self, corpus_payload):
        self.prepared += 1

    def search(self, item, *, limit, use_scope=True):
        self.searched.append(str(item.get("id")))
        return [
            evaluation.RetrievedFact(fact_id=fid, score=max(fts, vector), fts_score=fts,
                                     vector_similarity=vector)
            for fid, fts, vector in self.script.get(item["id"], [])
        ][:limit]

    def stats(self):
        return {"write_calls": 0, "index_latency_ms": [], "read_generation_calls": 0}


def run(script=None):
    return evaluation.evaluate_strategy(
        ScriptedStrategy(script or SCRIPT), corpus(), questions()
    )


class TrackSplitTests(unittest.TestCase):
    def test_response_questions_are_listed_and_not_run(self) -> None:
        run_result = run()
        metrics = run_result.metrics
        self.assertEqual(metrics["retrieval_questions"], 2)
        self.assertEqual(metrics["response_questions"], 2)
        self.assertEqual(metrics["response_status"], "not_run")
        self.assertIsNone(metrics["response_pass_rate"], "没真实运行就不许给通过率")
        self.assertEqual(metrics["response_passed_count"], 0)
        self.assertEqual(metrics["response_question_ids"], ["Q-REJ", "Q-UNK"])
        self.assertEqual(
            metrics["response_expectations"], {"reject_untrusted": 1, "unknown": 1}
        )

    def test_response_questions_are_not_searched_or_counted_in_recall(self) -> None:
        strategy = ScriptedStrategy(SCRIPT)
        run_result = evaluation.evaluate_strategy(strategy, corpus(), questions())
        self.assertNotIn("Q-REJ", strategy.searched, "response 题不该跑检索")
        self.assertNotIn("Q-UNK", strategy.searched, "response 题不该跑检索")
        # 只有 Q-ANS、Q-NEG 是有可信事实的检索题；response 题不进召回分母。
        self.assertEqual(run_result.metrics["retrieval_answer_questions"], 2)
        self.assertAlmostEqual(run_result.metrics["recall_at_5"], 1.0)


class MrrTests(unittest.TestCase):
    """MRR@5：第一条可信事实名次的倒数，用来区分"第 1 名"和"第 5 名"。"""

    def _only(self, qid: str) -> dict:
        payload = questions()
        payload["questions"] = [item for item in payload["questions"] if item["id"] == qid]
        payload["expected_total"] = 1
        return payload

    def _run(self, script: dict, qid: str = "Q-ANS"):
        return evaluation.evaluate_strategy(
            ScriptedStrategy(script), corpus(), self._only(qid)
        )

    def test_mrr_distinguishes_first_from_fifth_rank(self) -> None:
        first = self._run({"Q-ANS": [("F1", 1.0, 0.0)]})
        fifth = self._run(
            {
                "Q-ANS": [
                    ("F4", 0.95, 0.95),
                    ("F5", 0.90, 0.90),
                    ("F6", 0.85, 0.85),
                    ("F7", 0.80, 0.80),
                    ("F1", 0.70, 0.70),
                ]
            }
        )
        self.assertAlmostEqual(first.metrics["mrr_at_5"], 1.0)
        self.assertAlmostEqual(fifth.metrics["mrr_at_5"], 0.2)
        self.assertAlmostEqual(first.metrics["recall_at_5"], 1.0)
        self.assertAlmostEqual(fifth.metrics["recall_at_5"], 1.0)

    def test_questions_without_trusted_facts_stay_out_of_the_mrr_denominator(self) -> None:
        # Q-ANS/Q-NEG 第 1 名命中 → 1.0；response 题（Q-REJ/Q-UNK）不进 MRR 分母。
        run_result = run({"Q-ANS": [("F1", 1.0, 0.0)], "Q-NEG": [("F3", 1.0, 0.0)]})
        self.assertAlmostEqual(run_result.metrics["mrr_at_5"], 1.0)
        self.assertEqual(run_result.metrics["retrieval_answer_questions"], 2)

    def test_precision_at_3_is_gone_and_rank_five_still_counts_as_hit(self) -> None:
        run_result = self._run(
            {
                "Q-ANS": [
                    ("F4", 0.95, 0.95),
                    ("F5", 0.90, 0.90),
                    ("F6", 0.85, 0.85),
                    ("F7", 0.80, 0.80),
                    ("F1", 0.70, 0.70),
                ]
            }
        )
        self.assertNotIn("precision_at_3", run_result.metrics, "P@3 不再是主指标")
        self.assertFalse(hasattr(evaluation.EvalPolicy(), "precision_k"), "P@3 门槛字段已删")
        record = run_result.per_question[0]
        self.assertEqual(record["top_ids"][-1], "F1")
        self.assertEqual(record["verdict"], "hit", "第 5 名命中照样算命中，P@3 不影响判定")
        self.assertAlmostEqual(record["mrr"], 0.2)


class RetrievalObservationNamingTests(unittest.TestCase):
    """回答轨道与检索轨道分开：无真实回答时不许编造任何“空置成功率”。"""

    def test_response_track_has_no_retrieval_observation_metrics(self) -> None:
        metrics = run().metrics
        for key in (
            "retrieval_empty_rate",
            "retrieval_empty_count",
            "retrieval_filled_count",
            "retrieval_empty_expected_questions",
        ):
            self.assertNotIn(key, metrics)
        self.assertNotIn("no_answer_empty_rate", metrics)
        self.assertNotIn("no_answer_filled_count", metrics)

    def test_response_questions_never_produce_a_retrieval_verdict(self) -> None:
        run_result = run({"Q-ANS": [("F1", 0.9, 0.9)]})
        self.assertNotIn(
            "Q-UNK", [record["id"] for record in run_result.per_question],
            "无答案题走回答轨道，不再靠 TopK 判空置",
        )
        # 检索题照样进召回分母，response 题既不命中也不算失误。
        self.assertEqual(run_result.metrics["retrieval_answer_questions"], 2)


class NegativeExpectationTests(unittest.TestCase):
    """``response_expectation=negative`` 有可信否定事实时就是普通检索答案题。"""

    def test_negative_fact_returned_is_a_normal_hit_not_a_failure(self) -> None:
        run_result = run({"Q-ANS": [("F1", 0.9, 0.9)], "Q-NEG": [("F3", 0.9, 0.9)]})
        record = next(r for r in run_result.per_question if r["id"] == "Q-NEG")
        self.assertEqual(record["response_expectation"], "negative")
        self.assertEqual(record["verdict"], "hit")
        self.assertEqual(record["matched_ids"], ["F3"])
        self.assertEqual(record["error_ids"], [])
        metrics = run_result.metrics
        self.assertEqual(metrics["error_injection_count"], 0, "返回可信否定事实不算误注入")
        self.assertEqual(metrics["stale_in_topk_count"], 0)
        self.assertEqual(metrics["retrieval_answer_questions"], 2)
        self.assertAlmostEqual(metrics["mrr_at_5"], 1.0)

    def test_negative_expectation_without_trusted_fact_goes_to_the_response_track(self) -> None:
        payload = questions()
        payload["questions"] = [
            question(
                "Q-NEG2",
                "阿岚养过猫吗？",
                [],
                evaluation_track="response",
                response_expectation="negative",
            )
        ]
        payload["expected_total"] = 1
        run_result = evaluation.evaluate_strategy(ScriptedStrategy({}), corpus(), payload)
        self.assertEqual(run_result.per_question, (), "没有可信答案的题不进检索判定")
        self.assertEqual(run_result.metrics["retrieval_answer_questions"], 0)
        self.assertIsNone(run_result.metrics["recall_at_5"])
        self.assertEqual(run_result.metrics["response_status"], "not_run")


class ResponseTrackTests(unittest.TestCase):
    def test_reject_untrusted_cannot_pass_by_retrieval_hit(self) -> None:
        payload = questions()
        payload["questions"] = [item for item in payload["questions"] if item["id"] == "Q-REJ"]
        payload["expected_total"] = 1
        run_result = evaluation.evaluate_strategy(
            ScriptedStrategy({"Q-REJ": [("F1", 0.9, 0.9)]}), corpus(), payload
        )
        metrics = run_result.metrics
        self.assertEqual(metrics["retrieval_questions"], 0)
        self.assertIsNone(metrics["recall_at_5"], "没有检索样本就不许报 0%")
        self.assertIsNone(metrics["mrr_at_5"])
        self.assertEqual(metrics["response_status"], "not_run")
        self.assertIsNone(metrics["response_pass_rate"])
        self.assertEqual(metrics["response_passed_count"], 0, "未运行不算通过")
        self.assertEqual(run_result.per_question, (), "response 题不产出检索判定")

    def test_response_expectations_are_counted_separately(self) -> None:
        run_result = run()
        self.assertEqual(
            run_result.metrics["response_expectations"],
            {"reject_untrusted": 1, "unknown": 1},
        )


class DatasetContractTests(unittest.TestCase):
    """冻结字段：evaluation_track／response_expectation。"""

    def _dataset(self) -> dict:
        return {"corpus": corpus(), "questions": questions()}

    def test_frozen_fields_validate_and_stage_the_stats(self) -> None:
        report = evaluation.validate_dataset(**self._dataset())
        self.assertTrue(report.ok, [issue.as_dict() for issue in report.errors])
        stats = report.stats
        self.assertEqual(stats["questions"], 4)
        self.assertEqual(stats["retrieval_questions"], 2)
        self.assertEqual(stats["response_questions"], 2)
        self.assertNotIn("retrieval_empty_expected", stats)
        self.assertEqual(stats["retrieval_answer_questions"], 2)
        self.assertEqual(stats["tracks"], {"retrieval": 2, "response": 2})
        self.assertEqual(
            stats["response_expectations"], {"reject_untrusted": 1, "unknown": 1}
        )
        self.assertEqual(stats["scope_types"], {"group": 4})
        self.assertNotIn("no_answer_probes", stats)

    def test_missing_frozen_field_is_rejected(self) -> None:
        data = self._dataset()
        del data["questions"]["questions"][0]["evaluation_track"]
        report = evaluation.validate_dataset(**data)
        self.assertIn("missing_field", [issue.code for issue in report.errors])

    def test_bad_field_values_are_rejected(self) -> None:
        data = self._dataset()
        data["questions"]["questions"][0]["evaluation_track"] = "generation"
        data["questions"]["questions"][1]["response_expectation"] = "maybe"
        codes = [issue.code for issue in evaluation.validate_dataset(**data).errors]
        self.assertIn("bad_evaluation_track", codes)
        self.assertIn("bad_response_expectation", codes)

    def test_reject_untrusted_must_stay_on_the_response_track(self) -> None:
        data = self._dataset()
        data["questions"]["questions"][2]["evaluation_track"] = "retrieval"
        codes = [issue.code for issue in evaluation.validate_dataset(**data).errors]
        self.assertIn("reject_untrusted_requires_response", codes)

    def test_unknown_expectation_must_not_declare_trusted_answers(self) -> None:
        data = self._dataset()
        data["questions"]["questions"][3]["trusted"] = [{"fact_id": "F1", "answer": ""}]
        codes = [issue.code for issue in evaluation.validate_dataset(**data).errors]
        self.assertIn("expectation_conflicts_with_trusted", codes)

    def test_retrieval_question_requires_trusted_answer(self) -> None:
        data = self._dataset()
        item = data["questions"]["questions"][0]
        item["trusted"] = []
        item["gold_sources"] = []
        codes = [issue.code for issue in evaluation.validate_dataset(**data).errors]
        self.assertIn("missing_answer", codes)


class ReportContractTests(unittest.TestCase):
    def _report(self) -> dict:
        payload = {"corpus": corpus(), "questions": questions()}
        validation = evaluation.validate_dataset(**payload)
        comparison = evaluation.evaluate_dataset_with_strategies(
            [ScriptedStrategy(SCRIPT)],
            payload["corpus"],
            payload["questions"],
            backend="scripted",
        )
        return evaluation.build_report(
            validation, comparison, generated_at="2026-11-28T12:00:00+08:00"
        )


    def test_runs_report_mrr_and_drop_precision_and_pseudo_gates(self) -> None:
        report = self._report()
        run = report["runs"][0]
        self.assertIn("mrr_at_5", run["metrics"])
        self.assertNotIn("precision_at_3", run["metrics"])
        self.assertNotIn("gates", run)
        self.assertNotIn("hard_gates", report)
        self.assertNotIn("precision_k", report["meta"])

    def test_response_track_is_reported_as_not_run_without_pass_rate(self) -> None:
        tracks = self._report()["tracks"]
        self.assertEqual(tracks["retrieval"]["questions"], 2)
        self.assertEqual(tracks["response"]["questions"], 2)
        self.assertEqual(tracks["response"]["status"], "not_run")
        self.assertIsNone(tracks["response"]["pass_rate"])
        self.assertEqual(tracks["response"]["question_ids"], ["Q-REJ", "Q-UNK"])
        self.assertEqual(
            tracks["response"]["expectations"], {"reject_untrusted": 1, "unknown": 1}
        )

    def test_markdown_never_claims_no_answer_accuracy_and_keeps_tracks_apart(self) -> None:
        text = evaluation.render_markdown_report(self._report())
        self.assertIn("MRR@5", text)
        self.assertIn("not_run", text)
        self.assertIn("不给通过率", text)
        self.assertNotIn("无答案正确率", text)
        self.assertNotIn("检索空置", text)
        self.assertNotIn("空置观察", text)
        self.assertNotIn("Precision@3", text)
        self.assertNotIn("硬门", text)
        self.assertNotIn("DECISION.md", text)

    def test_breakdowns_carry_sample_counts_by_category_and_scope_type(self) -> None:
        report = self._report()
        person = report["category_breakdown"]["scripted"]["person_fact"]
        self.assertEqual(person["questions"], 2)
        self.assertIn("mrr_at_5", person)
        self.assertEqual(report["scope_breakdown"]["scripted"]["group"]["questions"], 2)
        # response 题不进检索明细：回答轨道单列，不能被算进 group 的检索样本。
        self.assertNotIn(
            "joke_rumor_roleplay", report["category_breakdown"]["scripted"]
        )


class DeadEmptyFieldTests(unittest.TestCase):
    """``retrieval_empty_expected`` 没有消费者：字段与派生统计都必须消失。

    ``retrieval_empty_expected`` 无实际消费端，本组用例锁定该字段既不能免除
    可信答案要求，也不再产出任何空置派生指标。
    """

    EMPTY_KEYS = (
        "retrieval_empty_expected",
        "retrieval_empty_expected_questions",
        "retrieval_empty_count",
        "retrieval_empty_rate",
        "retrieval_filled_count",
    )

    def test_legacy_flag_cannot_excuse_a_retrieval_question_without_trusted(self) -> None:
        payload = questions()
        item = next(q for q in payload["questions"] if q["id"] == "Q-UNK")
        item["evaluation_track"] = "retrieval"
        item["retrieval_empty_expected"] = True
        codes = [issue.code for issue in evaluation.validate_dataset(corpus(), payload).errors]
        self.assertIn("missing_answer", codes, "retrieval 题必须有 trusted，旧空置字段不能免掉这条")

    def test_validation_stats_expose_no_empty_observation_numbers(self) -> None:
        stats = evaluation.validate_dataset(corpus(), questions()).stats
        for key in self.EMPTY_KEYS:
            self.assertNotIn(key, stats, f"校验统计里不该再有 {key}")

    def test_runner_metrics_and_records_expose_no_empty_observation_numbers(self) -> None:
        run_result = run()
        for key in self.EMPTY_KEYS:
            self.assertNotIn(key, run_result.metrics, f"指标里不该再有 {key}")
        for record in run_result.per_question:
            for key in self.EMPTY_KEYS:
                self.assertNotIn(key, record, f"逐题记录里不该再有 {key}")

    def test_sweep_rows_expose_no_empty_observation_columns(self) -> None:
        sweep = evaluation.sweep_vector_floor(
            ScriptedStrategy(SCRIPT), corpus(), questions(), (0.35, 0.55)
        )
        for row in sweep.rows:
            for key in self.EMPTY_KEYS:
                self.assertNotIn(key, row, f"扫参行里不该再有 {key}")

    def test_public_fixture_carries_no_dead_field(self) -> None:
        questions_path = ROOT / "tests" / "fixtures" / "synthetic_memory_eval" / "questions.json"
        questions = evaluation.load_questions(questions_path)
        for item in questions["questions"]:
            self.assertNotIn("retrieval_empty_expected", item, f"{item['id']} 仍带死字段")

    def test_report_and_markdown_expose_no_empty_observation_sections(self) -> None:
        report = ReportContractTests()._report()
        self.assertNotIn("empty_expected_questions", report["tracks"]["retrieval"])
        for run_payload in report["runs"]:
            for key in self.EMPTY_KEYS:
                self.assertNotIn(key, run_payload["metrics"])
        text = evaluation.render_markdown_report(report)
        self.assertNotIn("检索空置", text)
        self.assertNotIn("空置观察", text)
        self.assertNotIn("retrieval_empty", text)


if __name__ == "__main__":
    unittest.main()
