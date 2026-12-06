"""生产画像评测测试：全虚构夹具、FTS5 真实基线、外部数据集入口。

本文件只依赖标准库：
- ``validate_dataset(..., require_synthetic=False)`` 支持生产画像（provenance／evidence／
  probe_check／人工复核必须 pending／换说法不得照抄原文）；
- ``SqliteFtsStrategy`` 是**真实** SQLite FTS5（trigram＋bm25）基线，不是伪检索；
- ``evaluate_dataset_with_strategies`` 允许把真实策略与内置伪策略放进同一张表；
- ``scripts/eval_memory.py`` 支持显式外部数据集路径并只在指定目录落报告。
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "scripts" / "memory_evaluation.py"
SCRIPT_PATH = ROOT / "scripts" / "eval_memory.py"
MODULE_NAME = "scripts.memory_evaluation"

G = "onebotv11+group+71"
G2 = "milky+group+72"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    if not path.is_file():
        raise RuntimeError(f"模块不存在：{path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"无法为 {path} 建立模块规格")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evaluation = _load(EVAL_PATH, MODULE_NAME)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
eval_script = _load(SCRIPT_PATH, "memory_eval_script_production")


def production_dataset() -> dict:
    """内容虚构，仅构造生产画像协议分支及 provenance／evidence／probe_check。"""
    corpus = {
        "version": 1,
        "synthetic": False,
        "provenance": {
            "source": "synthetic-fixture",
            "exported_at": "2040-02-28T12:00:00+08:00",
            "messages": 2,
            "scopes": [G, G2],
        },
        "messages": [
            {
                "message_id": "m:11",
                "scope": G,
                "speaker_id": "81",
                "speaker_name": "样本甲",
                "ts": "2040-02-22T01:21:00+08:00",
                "text": "我折了27只纸鸢，准备明天挂起来",
                "synthetic": False,
            },
            {
                "message_id": "m:21",
                "scope": G2,
                "speaker_id": "82",
                "speaker_name": "样本乙",
                "ts": "2040-02-24T09:57:00+08:00",
                "text": "我给模型船配的是双桅帆",
                "synthetic": False,
            },
        ],
        "facts": [
            {
                "fact_id": "PF1",
                "scope": G,
                "subject_id": "81",
                "subject_name": "样本甲",
                "kind": "person",
                "status": "active",
                "text": "样本甲折了 27 只纸鸢。",
                "valid_from": "2040-02-22T01:21:00+08:00",
                "valid_to": None,
                "superseded_by": None,
                "confidence": 0.9,
                "synthetic": False,
                "sources": [
                    {
                        "message_id": "m:11",
                        "scope": G,
                        "speaker_id": "81",
                        "ts": "2040-02-22T01:21:00+08:00",
                        "quoted_text": "我折了27只纸鸢",
                    }
                ],
            },
            {
                "fact_id": "PF2",
                "scope": G2,
                "subject_id": "82",
                "subject_name": "样本乙",
                "kind": "person",
                "status": "active",
                "text": "样本乙的模型船使用双桅帆。",
                "valid_from": "2040-02-24T09:57:00+08:00",
                "valid_to": None,
                "superseded_by": None,
                "confidence": 0.9,
                "synthetic": False,
                "sources": [
                    {
                        "message_id": "m:21",
                        "scope": G2,
                        "speaker_id": "82",
                        "ts": "2040-02-24T09:57:00+08:00",
                        "quoted_text": "双桅帆",
                    }
                ],
            },
            {
                "fact_id": "PF3",
                "scope": G,
                "subject_id": "81",
                "subject_name": "样本甲",
                "kind": "quote",
                "status": "active",
                "text": "虚构群友开玩笑说样本甲的纸鸢上漆率是 90%。",
                "valid_from": "2040-02-22T01:25:00+08:00",
                "valid_to": None,
                "superseded_by": None,
                "confidence": 0.3,
                "synthetic": False,
                "sources": [
                    {
                        "message_id": "m:11",
                        "scope": G,
                        "speaker_id": "81",
                        "ts": "2040-02-22T01:21:00+08:00",
                        "quoted_text": "",
                    }
                ],
            },
        ],
    }
    questions = {
        "version": 1,
        "synthetic": False,
        "expected_total": 2,
        "categories": {"person_fact": 1, "no_answer": 1},
        "questions": [
            {
                "id": "P-001",
                "category": "person_fact",
                "scope": G,
                "cutoff": "2040-02-28T12:00:00+08:00",
                "subject_id": "81",
                "question": "样本甲总共折了几只纸鸢？",
                "trusted": [{"fact_id": "PF1", "answer": "27 只"}],
                "gold_sources": ["m:11"],
                "forbidden_old": [],
                "unreliable": [],
                "lure_facts": ["PF2"],
                "future_facts": [],
                "evidence": ["m:11", "m:21"],
                "evaluation_track": "retrieval",
                "response_expectation": "answer",
                "manual_review": "pending",
                "notes": "",
            },
            {
                "id": "P-002",
                "category": "no_answer",
                "scope": G,
                "cutoff": "2040-02-28T12:00:00+08:00",
                "subject_id": "81",
                "question": "样本甲的纸鸢上漆率是多少？",
                "trusted": [],
                "gold_sources": [],
                "forbidden_old": [],
                "unreliable": [],
                "lure_facts": [],
                "future_facts": [],
                "evidence": ["m:11"],
                "probe_check": {
                    "terms": ["上漆率"],
                    "matches_before_cutoff": 0,
                    "checked_at": "2040-02-28T12:00:00+08:00",
                },
                "evaluation_track": "response",
                "response_expectation": "unknown",
                "manual_review": "pending",
                "notes": "",
            },
        ],
    }
    return {"corpus": corpus, "questions": questions}


def validate(data: dict, **kwargs):
    kwargs.setdefault("require_synthetic", False)
    return evaluation.validate_dataset(**data, **kwargs)


class ProductionProfileValidationTests(unittest.TestCase):
    def assert_error(self, report, code: str) -> None:
        codes = [issue.code for issue in report.errors]
        self.assertIn(code, codes, f"未报出 {code}，实际：{codes}")

    def test_production_dataset_validates(self):
        report = validate(production_dataset())
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])
        self.assertEqual(report.stats["questions"], 2)
        self.assertEqual(report.stats["manual_confirmed"], 0)

    def test_synthetic_profile_still_rejects_production_data(self):
        report = evaluation.validate_dataset(**production_dataset())
        self.assert_error(report, "not_synthetic")

    def test_requires_provenance(self):
        data = production_dataset()
        del data["corpus"]["provenance"]
        report = validate(data)
        self.assert_error(report, "missing_provenance")

    def test_provenance_message_count_must_match(self):
        data = production_dataset()
        data["corpus"]["provenance"]["messages"] = 99
        report = validate(data)
        self.assert_error(report, "provenance_count_mismatch")

    def test_requires_evidence_ids(self):
        data = production_dataset()
        del data["questions"]["questions"][0]["evidence"]
        report = validate(data)
        self.assert_error(report, "missing_evidence")

    def test_evidence_must_exist_in_corpus(self):
        data = production_dataset()
        data["questions"]["questions"][0]["evidence"] = ["m:999"]
        report = validate(data)
        self.assert_error(report, "unknown_evidence")

    def test_probe_requires_declared_absence_check(self):
        data = production_dataset()
        del data["questions"]["questions"][1]["probe_check"]
        report = validate(data)
        self.assert_error(report, "probe_check_missing")

    def test_probe_matches_must_be_a_non_negative_integer(self):
        data = production_dataset()
        data["questions"]["questions"][1]["probe_check"]["matches_before_cutoff"] = -1
        report = validate(data)
        self.assert_error(report, "bad_probe_check")

    def test_unknown_response_may_record_probe_matches(self):
        # “无答案 ≠ 检索空”：同域有噪声命中时仍可回答 unknown，探针只记录命中数。
        data = production_dataset()
        data["questions"]["questions"][1]["probe_check"]["matches_before_cutoff"] = 3
        report = validate(data)
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])

    def test_premature_confirmation_is_rejected(self):
        data = production_dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data)
        self.assert_error(report, "premature_confirmation")

    def test_confirmed_allowed_when_explicitly_requested(self):
        data = production_dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data, require_pending_review=False)
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])
        self.assertEqual(report.stats["manual_confirmed"], 1)

    def test_source_copying_is_rejected(self):
        data = production_dataset()
        data["questions"]["questions"][0]["question"] = data["corpus"]["messages"][0]["text"]
        report = validate(data, check_source_copy=True)
        self.assert_error(report, "question_copies_source")

    def test_reworded_question_passes_copy_check(self):
        report = validate(production_dataset(), check_source_copy=True)
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])


class SqliteFtsStrategyTests(unittest.TestCase):
    def make(self, **kwargs):
        return evaluation.SqliteFtsStrategy(**kwargs)

    def test_strategy_is_real_backend_not_fake(self):
        strategy = self.make()
        self.assertFalse(getattr(strategy, "synthetic_backend"))
        self.assertEqual(strategy.name, "fts5")

    def test_facts_mode_finds_fact_by_substring(self):
        strategy = self.make()
        strategy.prepare(production_dataset()["corpus"])
        hits = strategy.search(
            {"question": "折了多少只纸鸢", "scope": G}, limit=5
        )
        self.assertTrue(hits)
        self.assertEqual(hits[0].fact_id, "PF1")

    def test_facts_mode_respects_scope(self):
        strategy = self.make()
        strategy.prepare(production_dataset()["corpus"])
        hits = strategy.search({"question": "折了多少只纸鸢", "scope": G2}, limit=5)
        self.assertEqual(hits, [])

    def test_messages_mode_maps_message_hits_to_facts(self):
        strategy = self.make(source="messages")
        strategy.prepare(production_dataset()["corpus"])
        hits = strategy.search({"question": "双桅帆是啥意思", "scope": G2}, limit=5)
        self.assertEqual([hit.fact_id for hit in hits], ["PF2"])

    def test_unmatched_query_returns_nothing(self):
        strategy = self.make()
        strategy.prepare(production_dataset()["corpus"])
        self.assertEqual(strategy.search({"question": "今天天气怎么样", "scope": G}, limit=5), [])

    def test_stats_report_index_writes(self):
        strategy = self.make()
        strategy.prepare(production_dataset()["corpus"])
        stats = strategy.stats()
        self.assertEqual(stats["write_calls"], 3)
        self.assertEqual(stats["read_generation_calls"], 0)
        self.assertTrue(stats["index_latency_ms"])

    def test_runner_marks_real_backend_without_fake_gate(self):
        comparison = evaluation.evaluate_dataset_with_strategies(
            [evaluation.SqliteFtsStrategy()],
            production_dataset()["corpus"],
            production_dataset()["questions"],
            backend="real-fts5",
            backend_notice="SQLite FTS5 基线",
        )
        run = comparison["runs"][0]
        self.assertEqual(run.metrics["backend"], "injected")
        self.assertFalse(run.metrics["relevance_gate"])
        self.assertEqual(comparison["backend"], "real-fts5")
        self.assertIn("SQLite FTS5", comparison["backend_notice"])


class MixedStrategyEvaluationTests(unittest.TestCase):
    def test_mixed_runs_and_controls(self):
        corpus = production_dataset()["corpus"]
        questions = production_dataset()["questions"]
        comparison = evaluation.evaluate_dataset_with_strategies(
            [
                evaluation.NoMemoryStrategy(),
                evaluation.FtsStrategy(),
                evaluation.SqliteFtsStrategy(),
            ],
            corpus,
            questions,
            backend="mixed",
            backend_notice="真实 FTS5＋伪检索同场",
        )
        names = [run.name for run in comparison["runs"]]
        self.assertEqual(names, ["none", "fts", "fts5"])
        # 真实策略与伪策略都做"去掉 scope"对照；none 不产生对照。
        self.assertEqual([run.name for run in comparison["negative_controls"]], ["fts", "fts5"])

    def test_report_separates_real_backend_from_baseline(self):
        corpus = production_dataset()["corpus"]
        questions = production_dataset()["questions"]
        comparison = evaluation.evaluate_dataset_with_strategies(
            [evaluation.NoMemoryStrategy(), evaluation.FtsStrategy(), evaluation.SqliteFtsStrategy()],
            corpus,
            questions,
            backend="mixed",
            backend_notice="真实 FTS5＋伪检索同场",
        )
        validation = validate(production_dataset())
        report = evaluation.build_report(validation, comparison, ground_truth="production")
        self.assertEqual(report["meta"]["real_backends"], ["fts5"])
        self.assertEqual(report["meta"]["fake_backends"], ["fts"])
        self.assertIn("not-connected", report["meta"]["embedding"])
        text = evaluation.render_markdown_report(report)
        self.assertIn("策略同场指标", text)
        self.assertIn("相关性空置门", text)

    def test_fake_backends_entrypoint_unchanged(self):
        comparison = evaluation.evaluate_dataset_with_fake_backends(
            production_dataset()["corpus"], production_dataset()["questions"]
        )
        self.assertEqual(comparison["backend"], "fake")
        self.assertEqual(len(comparison["runs"]), 4)
        self.assertEqual(len(comparison["negative_controls"]), 3)


class ProductionScriptTests(unittest.TestCase):
    def _write_dataset(self, tmp: Path, data: dict | None = None) -> Path:
        dataset = tmp / "dataset"
        dataset.mkdir()
        payload = data or production_dataset()
        (dataset / "corpus.json").write_text(
            json.dumps(payload["corpus"], ensure_ascii=False), encoding="utf-8"
        )
        (dataset / "questions.json").write_text(
            json.dumps(payload["questions"], ensure_ascii=False), encoding="utf-8"
        )
        return dataset

    def test_script_runs_production_dataset_with_real_fts5(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write_dataset(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                [
                    "--dataset-dir",
                    str(dataset),
                    "--out-dir",
                    str(out),
                    "--profile",
                    "production",
                    "--strategies",
                    "fake+fts5",
                    "--allow-partial-categories",
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["dataset"]["ok"])
            self.assertEqual(payload["meta"]["ground_truth"], "production")
            names = [run["name"] for run in payload["runs"]]
            self.assertEqual(names, ["none", "fts", "vector", "hybrid", "fts5"])
            self.assertEqual(payload["manual_review"]["confirmed"], 0)
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("待复核数据集", text)
            self.assertIn("FTS5", text)

    def test_script_rejects_production_dataset_without_profile_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write_dataset(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                ["--dataset-dir", str(dataset), "--out-dir", str(out)]
            )
            self.assertEqual(code, 2)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["dataset"]["ok"])


H = "qqtpc+group+73"


def _prod_msg(mid: str, ts: str, text: str) -> dict:
    return {
        "message_id": mid,
        "scope": H,
        "speaker_id": "83",
        "speaker_name": "样本丙",
        "ts": ts,
        "text": text,
        "synthetic": False,
    }


def _prod_fact(fid: str, text: str, source: str, ts: str, quote: str, **kw) -> dict:
    base = {
        "fact_id": fid,
        "scope": H,
        "subject_id": "83",
        "subject_name": "样本丙",
        "kind": "decision",
        "status": "active",
        "text": text,
        "valid_from": ts,
        "valid_to": None,
        "superseded_by": None,
        "confidence": 0.9,
        "synthetic": False,
        "sources": [
            {"message_id": source, "scope": H, "speaker_id": "83", "ts": ts, "quoted_text": quote}
        ],
    }
    base.update(kw)
    return base


def semantics_corpus() -> dict:
    """内容虚构，仅用生产画像分支验证不可信事实与历史 cutoff 替代链。

    - ``P01`` 状态是数据集侧的 ``unreliable``（吹牛段子），只能当 reject_untrusted 的反例；
    - ``T12``（旧方案）被 ``T11``（新方案）取代，但后者 00:50 生效；
    - ``T03``（旧配比）被 ``T04``（新配比）取代，但后者 21:14 生效。
    """
    return {
        "version": 1,
        "synthetic": False,
        "provenance": {
            "source": "synthetic-fixture",
            "exported_at": "2040-02-28T12:00:00+08:00",
            "messages": 6,
            "scopes": [H],
        },
        "messages": [
            _prod_msg("m:31", "2040-02-04T22:33:53+08:00", "我每天都去钟塔书屋或者纸月图书馆"),
            _prod_msg("m:32", "2040-02-04T22:30:06+08:00", "这两次我去了玻璃屋看展"),
            _prod_msg("m:33", "2040-02-25T00:34:43+08:00", "花圃的灌溉方案还是竹管引水"),
            _prod_msg("m:34", "2040-02-25T00:36:02+08:00", "灌溉改成陶罐滴灌，旧布置已留图"),
            _prod_msg("m:35", "2040-02-26T19:02:16+08:00", "纸浆太稠，配比是三份浆一份水"),
            _prod_msg("m:36", "2040-02-26T21:14:22+08:00", "新配比是两份浆一份水"),
        ],
        "facts": [
            _prod_fact(
                "P01",
                "样本丙开玩笑说每天都去钟塔书屋；同期只说这两次去了玻璃屋看展。",
                "m:31",
                "2040-02-04T22:33:53+08:00",
                "每天都去钟塔书屋",
                kind="quote",
                status="unreliable",
                confidence=0.3,
            ),
            _prod_fact(
                "P02",
                "样本丙说这两次去了玻璃屋看展。",
                "m:32",
                "2040-02-04T22:30:06+08:00",
                "这两次我去了玻璃屋看展",
                kind="person",
            ),
            _prod_fact(
                "T12",
                "原来的灌溉方案是竹管引水。",
                "m:33",
                "2040-02-25T00:34:43+08:00",
                "竹管引水",
                superseded_by="T11",
            ),
            _prod_fact(
                "T11",
                "新的灌溉方案是陶罐滴灌，已试水。",
                "m:34",
                "2040-02-25T00:50:12+08:00",
                "陶罐滴灌",
            ),
            _prod_fact(
                "T03",
                "旧的纸浆配比是三份浆一份水。",
                "m:35",
                "2040-02-26T19:02:16+08:00",
                "三份浆一份水",
                kind="group_event",
                superseded_by="T04",
            ),
            _prod_fact(
                "T04",
                "新的纸浆配比是两份浆一份水。",
                "m:36",
                "2040-02-26T21:14:22+08:00",
                "两份浆一份水",
                kind="group_event",
            ),
        ],
    }


def _question(**kw) -> dict:
    base = {
        "id": "S-001",
        "category": "person_fact",
        "scope": H,
        "cutoff": "2040-02-28T12:00:00+08:00",
        "subject_id": "83",
        "question": "样本丙这两次去哪里看展？",
        "trusted": [{"fact_id": "P02", "answer": "玻璃屋"}],
        "gold_sources": ["m:32"],
        "forbidden_old": [],
        "unreliable": [],
        "lure_facts": [],
        "future_facts": [],
        "evidence": ["m:31", "m:32"],
        "evaluation_track": "retrieval",
        "response_expectation": "answer",
        "manual_review": "pending",
        "notes": "",
    }
    base.update(kw)
    return base


def semantics_dataset(*questions: dict) -> dict:
    items = list(questions) or [_question()]
    categories: dict[str, int] = {}
    for item in items:
        categories[item["category"]] = categories.get(item["category"], 0) + 1
    return {
        "corpus": semantics_corpus(),
        "questions": {
            "version": 1,
            "synthetic": False,
            "expected_total": len(items),
            "categories": categories,
            "questions": items,
        },
    }


def response_reject_question(**kw) -> dict:
    base = {
        "id": "S-101",
        "category": "no_answer",
        "question": "样本丙说每天都去钟塔书屋，可以当作稳定事实吗？",
        "trusted": [],
        "gold_sources": ["m:31"],
        "unreliable": ["P01"],
        "evidence": ["m:31", "m:32"],
        "evaluation_track": "response",
        "response_expectation": "reject_untrusted",
    }
    base.update(kw)
    return _question(**base)


def historical_question(**kw) -> dict:
    base = {
        "id": "S-201",
        "category": "time_change",
        "question": "花圃改造前使用哪种灌溉方案？",
        "trusted": [{"fact_id": "T12", "answer": "竹管引水"}],
        "gold_sources": ["m:33"],
        "evidence": ["m:33"],
        "cutoff": "2040-02-25T00:36:00+08:00",
    }
    base.update(kw)
    return _question(**base)


class ResponseSemanticsValidationTests(unittest.TestCase):
    """共享校验器必须正确识别回答轨语义，不把双轨字段误判为错误。"""

    def assert_no_error(self, report, code: str) -> None:
        codes = [issue.code for issue in report.errors]
        self.assertNotIn(code, codes, f"不该报出 {code}，实际：{codes}")

    def assert_error(self, report, code: str) -> None:
        codes = [issue.code for issue in report.errors]
        self.assertIn(code, codes, f"未报出 {code}，实际：{codes}")

    def test_unreliable_fact_status_is_declared_status(self):
        report = validate(semantics_dataset(response_reject_question()))
        self.assert_no_error(report, "bad_fact_status")

    def test_response_gold_source_may_be_unreliable_evidence(self):
        # 否定／不可信证据不是"可信召回"，但它是这道题的金来源。
        report = validate(semantics_dataset(response_reject_question()))
        self.assert_no_error(report, "gold_source_not_in_trusted")
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])

    def test_response_gold_source_must_still_be_declared_evidence(self):
        # 放宽到 evidence 为止：金来源仍必须在这道题声明过的原文里。
        report = validate(
            semantics_dataset(
                response_reject_question(gold_sources=["m:31"], evidence=["m:32"])
            )
        )
        self.assert_error(report, "gold_source_not_in_evidence")

    def test_retrieval_gold_source_still_needs_trusted_backing(self):
        report = validate(
            semantics_dataset(_question(gold_sources=["m:31"], trusted=[{"fact_id": "P02", "answer": "玻璃屋"}]))
        )
        self.assert_error(report, "gold_source_not_in_trusted")

    def test_unreliable_fact_cannot_be_the_trusted_answer(self):
        report = validate(
            semantics_dataset(
                _question(
                    trusted=[{"fact_id": "P01", "answer": "每天都去钟塔书屋"}],
                    gold_sources=["m:31"],
                )
            )
        )
        self.assert_error(report, "trusted_not_active")

    def test_response_question_does_not_warn_about_unreliable_marker(self):
        report = validate(semantics_dataset(response_reject_question()))
        codes = [issue.code for issue in report.warnings]
        self.assertNotIn("unreliable_not_active", codes)

    def test_retrieval_question_warns_when_negative_example_cannot_be_retrieved(self):
        # 检索题把"已过期"的事实列为不可信候选项：它进不了候选池，负例没有检验力。
        report = validate(
            semantics_dataset(
                _question(
                    unreliable=["T03"],
                    cutoff="2040-02-28T12:00:00+08:00",
                    future_facts=[],
                )
            )
        )
        codes = [issue.code for issue in report.warnings]
        self.assertIn("unreliable_not_active", codes)


class HistoricalCutoffValidationTests(unittest.TestCase):
    """active 判断按 cutoff，不看今天有没有被替代。"""

    def codes(self, report) -> list[str]:
        return [issue.code for issue in report.errors]

    def test_historical_trusted_is_active_before_replacement_starts(self):
        report = validate(semantics_dataset(historical_question()))
        self.assertNotIn("trusted_not_active", self.codes(report))
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])

    def test_historical_trusted_is_inactive_after_replacement_starts(self):
        report = validate(
            semantics_dataset(historical_question(cutoff="2040-02-25T00:51:00+08:00"))
        )
        self.assertIn("trusted_not_active", self.codes(report))

    def test_explicit_valid_to_still_wins_over_supersession_pointer(self):
        data = semantics_dataset(historical_question())
        facts = {f["fact_id"]: f for f in data["corpus"]["facts"]}
        facts["T12"]["valid_to"] = "2040-02-25T00:36:02+08:00"
        report = validate(copy.deepcopy(data))
        self.assertNotIn("trusted_not_active", self.codes(report))
        data["questions"]["questions"][0]["cutoff"] = "2040-02-25T00:37:00+08:00"
        report_late = validate(copy.deepcopy(data))
        self.assertIn("trusted_not_active", self.codes(report_late))


class HistoricalCutoffRunnerTests(unittest.TestCase):
    """真实 runner（SQLite FTS5 基线）也要按 cutoff 取回历史可信事实。"""

    def test_runner_returns_historical_trusted_fact_at_cutoff(self):
        run = evaluation.evaluate_strategy(
            evaluation.SqliteFtsStrategy(),
            semantics_corpus(),
            semantics_dataset(historical_question())["questions"],
        )
        record = run.per_question[0]
        self.assertEqual(record["verdict"], "hit", record)
        self.assertIn("T12", record["top_ids"])
        self.assertNotIn("T11", record["top_ids"], "cutoff 之后才生效的新值不能进 TopK")

    def test_runner_never_admits_unreliable_fact(self):
        run = evaluation.evaluate_strategy(
            evaluation.SqliteFtsStrategy(),
            semantics_corpus(),
            semantics_dataset(
                _question(
                    id="S-202",
                    question="样本丙每天都去钟塔书屋或纸月图书馆吗？",
                    trusted=[{"fact_id": "P02", "answer": "不是每天去，是这两次去玻璃屋看展"}],
                    gold_sources=["m:32"],
                    unreliable=["P01"],
                ),
                historical_question(),
            )["questions"],
        )
        record = next(r for r in run.per_question if r["id"] == "S-202")
        self.assertNotIn("P01", record["top_ids"], "unreliable 事实不能作为可信召回进 TopK")
        self.assertEqual(record["error_ids"], [])


if __name__ == "__main__":
    unittest.main()
