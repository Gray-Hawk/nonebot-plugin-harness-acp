"""长期记忆评测的数据格式校验测试。

被测模块：``memory/evaluation.py``。本文件只覆盖"数据格式 + 校验规则"，
不依赖 qdrant／fastembed／nonebot：评测基础设施要能在无模型环境里跑。
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "memory_evaluation.py"
MODULE_NAME = "scripts.memory_evaluation"
DATASET_DIR = ROOT / "tests" / "fixtures" / "synthetic_memory_eval"


def _load_eval():
    """按文件路径加载，绕开包 __init__ 与运行期依赖。"""
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    if not MODULE_PATH.is_file():
        raise RuntimeError(f"评测模块不存在：{MODULE_PATH}")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        raise RuntimeError(f"无法为 {MODULE_PATH} 建立模块规格")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


evaluation = _load_eval()


def _msg(mid: str, scope: str, speaker: str, ts: str, text: str) -> dict:
    return {
        "message_id": mid,
        "scope": scope,
        "speaker_id": speaker,
        "speaker_name": "合成用户" + speaker[-2:],
        "ts": ts,
        "text": text,
        "synthetic": True,
    }


def _fact(fid: str, scope: str, subject: str, text: str, sources: list[str], **kw) -> dict:
    base = {
        "fact_id": fid,
        "scope": scope,
        "subject_id": subject,
        "subject_name": "合成人物" + subject[-2:],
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
                "speaker_id": subject,
                "ts": "2026-09-01T20:00:00+08:00",
                "quoted_text": "",
            }
            for mid in sources
        ],
    }
    base.update(kw)
    return base


def mini_dataset() -> dict:
    """最小合法数据集：1 群 + 1 私聊，2 道题（1 道检索答案题、1 道回答题）。"""
    g = "qqtpc+group+900001"
    p = "qqtpc+private+910001"
    corpus = {
        "version": 1,
        "synthetic": True,
        "notice": "全部为合成样本",
        "messages": [
            _msg("m:900101", g, "910001", "2026-09-02T20:00:00+08:00", "我住在合成路 1 号。"),
            _msg("m:900102", g, "910002", "2026-09-03T20:00:00+08:00", "别点花生，我过敏。"),
            _msg("m:900201", p, "910001", "2026-09-04T20:00:00+08:00", "旧号码尾号 1111。"),
            _msg("m:900202", p, "910001", "2026-10-01T20:00:00+08:00", "新号码尾号 2222。"),
        ],
        "facts": [
            _fact("FX01", g, "910001", "合成人物住在合成路 1 号。", ["m:900101"]),
            _fact("FX02", g, "910002", "合成人物对花生过敏。", ["m:900102"]),
            _fact(
                "FX03",
                p,
                "910001",
                "合成人物的旧号码尾号 1111。",
                ["m:900201"],
                valid_to="2026-09-30T23:59:59+08:00",
                superseded_by="FX04",
            ),
            _fact("FX04", p, "910001", "合成人物的新号码尾号 2222。", ["m:900202"]),
        ],
    }
    questions = {
        "version": 1,
        "synthetic": True,
        "expected_total": 2,
        "categories": {"person_fact": 1, "no_answer": 1},
        "questions": [
            {
                "id": "Q-001",
                "category": "person_fact",
                "scope": g,
                "cutoff": "2026-11-28T00:00:00+08:00",
                "subject_id": "910001",
                "question": "合成人物住在哪儿？",
                "trusted": [{"fact_id": "FX01", "answer": "合成路 1 号"}],
                "gold_sources": ["m:900101"],
                "forbidden_old": [],
                "unreliable": [],
                "lure_facts": [],
                "evaluation_track": "retrieval",
                "response_expectation": "answer",
                "manual_review": "pending",
                "notes": "",
            },
            {
                "id": "Q-002",
                "category": "no_answer",
                "scope": g,
                "cutoff": "2026-11-28T00:00:00+08:00",
                "subject_id": "910001",
                "question": "合成人物的车牌号是多少？",
                "trusted": [],
                "gold_sources": [],
                "forbidden_old": [],
                "unreliable": [],
                "lure_facts": [],
                "evaluation_track": "response",
                "response_expectation": "unknown",
                "manual_review": "pending",
                "notes": "",
            },
        ],
    }
    return {"corpus": corpus, "questions": questions}


class DatasetValidationTests(unittest.TestCase):
    def assert_error(self, report, code: str) -> None:
        codes = [issue.code for issue in report.errors]
        self.assertIn(code, codes, f"未报出 {code}，实际：{codes}")

    def test_minimal_dataset_is_valid(self):
        report = evaluation.validate_dataset(**mini_dataset())
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])
        self.assertEqual(report.stats["questions"], 2)
        self.assertEqual(report.stats["retrieval_questions"], 1)
        self.assertEqual(report.stats["response_questions"], 1)
        self.assertEqual(report.stats["retrieval_answer_questions"], 1)
        self.assertNotIn("retrieval_empty_expected", report.stats)

    def test_requires_declared_total(self):
        data = mini_dataset()
        data["questions"]["expected_total"] = 82
        report = evaluation.validate_dataset(**data)
        self.assertFalse(report.ok)
        self.assert_error(report, "count_mismatch")

    def test_rejects_duplicate_question_ids(self):
        data = mini_dataset()
        q = copy.deepcopy(data["questions"]["questions"][0])
        data["questions"]["questions"].append(q)
        data["questions"]["categories"]["person_fact"] = 2
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "duplicate_id")

    def test_rejects_unknown_trusted_fact(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["trusted"] = [{"fact_id": "FX99", "answer": "x"}]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "unknown_fact")

    def test_rejects_trusted_fact_outside_scope(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["trusted"] = [{"fact_id": "FX04", "answer": "2222"}]
        data["questions"]["questions"][0]["gold_sources"] = ["m:900202"]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "trusted_scope_mismatch")

    def test_rejects_trusted_fact_superseded_at_cutoff(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["scope"] = "qqtpc+private+910001"
        data["questions"]["questions"][0]["trusted"] = [{"fact_id": "FX03", "answer": "1111"}]
        data["questions"]["questions"][0]["gold_sources"] = ["m:900201"]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "trusted_not_active")

    def test_rejects_gold_source_not_backed_by_trusted_fact(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["gold_sources"] = ["m:900102"]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "gold_source_not_in_trusted")

    def test_rejects_gold_source_missing_from_corpus(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["gold_sources"] = ["m:999999"]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "unknown_source")

    def test_rejects_unknown_expectation_with_trusted_answers(self):
        data = mini_dataset()
        data["questions"]["questions"][1]["trusted"] = [{"fact_id": "FX01", "answer": "x"}]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "expectation_conflicts_with_trusted")

    def test_rejects_retrieval_question_without_trusted_answer(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["trusted"] = []
        data["questions"]["questions"][0]["gold_sources"] = []
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "missing_answer")

    def test_rejects_unknown_unreliable_marker(self):
        data = mini_dataset()
        data["questions"]["questions"][1]["unreliable"] = ["FX99"]
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "unknown_fact")

    def test_rejects_non_synthetic_sample(self):
        data = mini_dataset()
        data["corpus"]["messages"][0]["synthetic"] = False
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "not_synthetic")

    def test_rejects_missing_manual_review_status(self):
        data = mini_dataset()
        data["questions"]["questions"][0]["manual_review"] = "done"
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "bad_manual_review")

    def test_detects_near_duplicate_questions(self):
        data = mini_dataset()
        clone = copy.deepcopy(data["questions"]["questions"][0])
        clone["id"] = "Q-003"
        clone["question"] = "合成人物现在住在哪儿？"
        data["questions"]["questions"].append(clone)
        data["questions"]["categories"]["person_fact"] = 2
        data["questions"]["expected_total"] = 3
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "near_duplicate")
        # 近似重复命中的两道题都不算"自动校验通过"，未卷入的探针题仍算通过。
        self.assertEqual(report.stats["auto_checked"], 1)

    def test_category_counts_must_match_meta(self):
        data = mini_dataset()
        data["questions"]["categories"] = {"person_fact": 2}
        report = evaluation.validate_dataset(**data)
        self.assert_error(report, "category_count_mismatch")


class PublicSyntheticDatasetTests(unittest.TestCase):
    """校验公开合成记忆评测集：覆盖全部 9 个题类、来源引用可追溯，且不含近似重复题目。"""

    @classmethod
    def setUpClass(cls):
        cls.corpus = evaluation.load_corpus(DATASET_DIR / "corpus.json")
        cls.questions = evaluation.load_questions(DATASET_DIR / "questions.json")
        cls.report = evaluation.validate_dataset(
            cls.corpus, cls.questions, require_all_categories=True
        )

    def test_dataset_validates(self):
        self.assertTrue(self.report.ok, [e.as_dict() for e in self.report.errors][:20])

    def test_fixture_question_count_and_all_categories(self):
        self.assertEqual(self.report.stats["questions"], 9)
        counts = self.report.stats["categories"]
        self.assertEqual(
            set(counts),
            {
                "person_fact",
                "group_event",
                "paraphrase",
                "verbatim_quote",
                "time_change",
                "joke_rumor_roleplay",
                "no_answer",
                "cross_scope_person",
                "corrected_old_fact",
            },
        )
        for category, count in counts.items():
            self.assertEqual(count, 1, f"题类 {category} 预期恰好 1 题，实际为 {count} 题")
        self.assertEqual(self.report.stats["retrieval_questions"], 7)
        self.assertEqual(self.report.stats["response_questions"], 2)
        self.assertEqual(self.report.stats["tracks"], {"retrieval": 7, "response": 2})
        self.assertEqual(
            self.report.stats["response_expectations"], {"reject_untrusted": 1, "unknown": 1}
        )

    def test_manual_confirmation_is_still_zero(self):
        self.assertEqual(self.report.stats["manual_confirmed"], 0)
        self.assertTrue(self.report.stats["pending_review"])

    def test_questions_are_not_reworded_duplicates(self):
        self.assertLess(
            self.report.stats["max_question_similarity"],
            self.report.stats["near_duplicate_threshold"],
        )


if __name__ == "__main__":
    unittest.main()
