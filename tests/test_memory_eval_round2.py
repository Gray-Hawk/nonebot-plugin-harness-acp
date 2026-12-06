"""人工复核单与 cutoff 约束测试：人工复核结果只能来自复核单，金标不得晚于 cutoff。

约束：
- ``validate_dataset(..., allowed_confirmed={题号})`` 只允许复核单已通过的题写
  ``manual_review=confirmed``；复核单里的题若仍是 pending、或出现复核单之外的
  confirmed，都必须报错——不能让数据集自己宣布"已确认"。
- 生产画像额外禁止金来源时间晚于 cutoff（用过未来消息当金标＝泄漏）。
- ``load_review_round`` 带回 ``confirmed_ids``，并与计数互相校验。
- ``scripts/eval_memory.py`` 的 ``--accept-review-confirmations`` 必须配
  ``--review-file``；``--dataset-revision`` 让报告写明算的是哪一版数据集。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.memory_evaluation import load_review_round, validate_dataset  # noqa: E402

EVAL_PATH = ROOT / "scripts" / "memory_evaluation.py"
SCRIPT_PATH = ROOT / "scripts" / "eval_memory.py"
MODULE_NAME = "scripts.memory_evaluation.round2_under_test"

G = "onebotv11+group+71"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dataset() -> dict:
    """两题内容虚构，仅构造生产画像字段及协议分支。"""
    corpus = {
        "version": 1,
        "synthetic": False,
        "provenance": {
            "source": "synthetic-fixture",
            "exported_at": "2040-02-28T12:00:00+08:00",
            "messages": 2,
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
                "message_id": "m:12",
                "scope": G,
                "speaker_id": "81",
                "speaker_name": "样本甲",
                "ts": "2040-02-29T01:21:00+08:00",
                "text": "补充一下，其实一共折了28只纸鸢",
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
            }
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
                "lure_facts": [],
                "future_facts": [],
                "evidence": ["m:11"],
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
    return validate_dataset(**data, **kwargs)


def review_sheet(tmp: Path, **overrides) -> Path:
    payload = {
        "round": 1,
        "reviewer": "synthetic-reviewer",
        "total": 2,
        "confirmed": 1,
        "needs_changes": 1,
        "change_ids": ["P-002"],
        "confirmed_ids": ["P-001"],
    }
    payload.update(overrides)
    path = tmp / "manual-review-round1.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class ReviewConfirmationGateTests(unittest.TestCase):
    def codes(self, report) -> list[str]:
        return [issue.code for issue in report.errors]

    def test_confirmed_outside_review_sheet_is_rejected(self):
        data = dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data, allowed_confirmed={"P-002"})
        self.assertIn("unreviewed_confirmation", self.codes(report))

    def test_confirmed_inside_review_sheet_is_allowed(self):
        data = dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data, allowed_confirmed={"P-001"})
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])
        self.assertEqual(report.stats["manual_confirmed"], 1)
        self.assertEqual(report.stats["pending_review"], 1)
        self.assertEqual(report.stats["confirmed_scope"], "review-round")

    def test_review_confirmed_id_left_pending_is_rejected(self):
        report = validate(dataset(), allowed_confirmed={"P-001"})
        self.assertIn("confirmation_missing", self.codes(report))

    def test_unknown_id_in_review_sheet_is_rejected(self):
        data = dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data, allowed_confirmed={"P-001", "P-999"})
        self.assertIn("unknown_confirmed_id", self.codes(report))

    def test_all_pending_scope_keeps_old_error(self):
        data = dataset()
        data["questions"]["questions"][0]["manual_review"] = "confirmed"
        report = validate(data)
        self.assertIn("premature_confirmation", self.codes(report))
        self.assertEqual(report.stats["confirmed_scope"], "all-pending")

    def test_allowed_confirmed_requires_the_gate(self):
        with self.assertRaises(ValueError):
            validate(dataset(), allowed_confirmed={"P-001"}, require_pending_review=False)


class GoldSourceTimeTests(unittest.TestCase):
    def test_gold_source_after_cutoff_is_rejected(self):
        data = dataset()
        item = data["questions"]["questions"][0]
        item["gold_sources"] = ["m:12"]
        item["evidence"] = ["m:11", "m:12"]
        report = validate(data)
        self.assertIn("gold_after_cutoff", [issue.code for issue in report.errors])

    def test_gold_source_before_cutoff_passes(self):
        report = validate(dataset())
        self.assertTrue(report.ok, [e.as_dict() for e in report.errors])

    def test_synthetic_profile_skips_gold_time_check(self):
        # 合成画像不做生产来源时效门，避免改变历史行为。
        data = dataset()
        data["corpus"]["synthetic"] = True
        data["questions"]["synthetic"] = True
        data["questions"]["questions"][0]["gold_sources"] = ["m:12"]
        for message in data["corpus"]["messages"]:
            message["synthetic"] = True
        for fact in data["corpus"]["facts"]:
            fact["synthetic"] = True
        report = validate_dataset(**data)
        self.assertNotIn("gold_after_cutoff", [issue.code for issue in report.errors])


class ReviewSheetLoaderTests(unittest.TestCase):
    def test_confirmed_ids_are_carried(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_review_round(review_sheet(Path(tmp)))
        self.assertEqual(data["confirmed_ids"], ["P-001"])

    def test_confirmed_ids_must_match_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = review_sheet(Path(tmp), total=3, confirmed=2)
            with self.assertRaises(ValueError):
                load_review_round(path)

    def test_change_id_cannot_also_be_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = review_sheet(Path(tmp), confirmed_ids=["P-002"])
            with self.assertRaises(ValueError):
                load_review_round(path)


class Round2ScriptTests(unittest.TestCase):
    def _write(self, tmp: Path, confirmed: bool) -> Path:
        payload = dataset()
        if confirmed:
            payload["questions"]["questions"][0]["manual_review"] = "confirmed"
        dataset_dir = tmp / "dataset"
        dataset_dir.mkdir()
        (dataset_dir / "corpus.json").write_text(
            json.dumps(payload["corpus"], ensure_ascii=False), encoding="utf-8"
        )
        (dataset_dir / "questions.json").write_text(
            json.dumps(payload["questions"], ensure_ascii=False), encoding="utf-8"
        )
        return dataset_dir

    def test_confirmed_dataset_needs_review_sheet_flag(self):
        script = _load(SCRIPT_PATH, "eval_memory_round2_under_test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = self._write(root, confirmed=True)
            review = review_sheet(root)
            out = root / "out"
            code = script.main(
                [
                    "--dataset-dir", str(dataset_dir),
                    "--out-dir", str(out),
                    "--profile", "production",
                    "--allow-partial-categories",
                    "--review-file", str(review),
                ]
            )
            self.assertEqual(code, 2)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["dataset"]["ok"])

    def test_accept_flag_reads_confirmed_ids_from_sheet(self):
        script = _load(SCRIPT_PATH, "eval_memory_round2_under_test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = self._write(root, confirmed=True)
            review = review_sheet(root)
            out = root / "out"
            code = script.main(
                [
                    "--dataset-dir", str(dataset_dir),
                    "--out-dir", str(out),
                    "--profile", "production",
                    "--allow-partial-categories",
                    "--review-file", str(review),
                    "--accept-review-confirmations",
                    "--dataset-revision", "round2",
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            markdown = (out / "report.md").read_text(encoding="utf-8")

        self.assertEqual(payload["manual_review"]["confirmed"], 1)
        self.assertEqual(payload["manual_review"]["pending"], 1)
        self.assertIn("第1轮复核通过 1/2", payload["manual_review"]["label"])
        self.assertIn("待下一轮复核 1 题", payload["manual_review"]["label"])
        self.assertEqual(
            payload["manual_review"]["round"]["dataset_revision"], "round2"
        )
        self.assertIn("round2", markdown)
        self.assertIn("第1轮复核通过 1/2", markdown)
        self.assertNotIn("不能把本表当最终结论", markdown)

    def test_pending_integration_line_follows_review_state(self):
        """复核后报告不能再写"全部 pending"：待集成点要跟着复核状态走。"""
        script = _load(SCRIPT_PATH, "eval_memory_round2_under_test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = self._write(root, confirmed=True)
            review = review_sheet(root)
            out = root / "out"
            code = script.main(
                [
                    "--dataset-dir", str(dataset_dir),
                    "--out-dir", str(out),
                    "--profile", "production",
                    "--allow-partial-categories",
                    "--review-file", str(review),
                    "--accept-review-confirmations",
                ]
            )
            self.assertEqual(code, 0)
            markdown = (out / "report.md").read_text(encoding="utf-8")

        self.assertNotIn("当前全部 pending", markdown)
        self.assertIn("仍有 1 题 pending", markdown)

    def test_accept_flag_requires_review_file(self):
        script = _load(SCRIPT_PATH, "eval_memory_round2_under_test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = self._write(root, confirmed=False)
            code = script.main(
                [
                    "--dataset-dir", str(dataset_dir),
                    "--out-dir", str(root / "out"),
                    "--profile", "production",
                    "--allow-partial-categories",
                    "--accept-review-confirmations",
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
