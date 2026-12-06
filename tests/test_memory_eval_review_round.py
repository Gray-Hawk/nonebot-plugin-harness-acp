"""人工复核轮次必须由外部复核单驱动，不能由数据集自己声明"已确认"。

用虚构复核人和变更单模拟第一轮：7 通过／2 待修订。报告必须写清
轮次、题号与“按修订前数据集计算”，否则会变成“9 题人工确认”的假结论。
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

from scripts.memory_evaluation import load_review_round  # noqa: E402

SCRIPT = ROOT / "scripts" / "eval_memory.py"
DATASET = ROOT / "tests" / "fixtures" / "synthetic_memory_eval"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_memory_review_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReviewRoundLoaderTests(unittest.TestCase):
    def test_contradictory_counts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            path.write_text(
                json.dumps({"total": 10, "confirmed": 9, "needs_changes": 3}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_review_round(path)

    def test_round_one_sheet_is_read_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            path.write_text(
                json.dumps(
                    {
                        "round": 1,
                        "reviewer": "synthetic-reviewer",
                        "total": 9,
                        "confirmed": 7,
                        "needs_changes": 2,
                        "change_ids": ["SYN-02", "SYN-05"],
                    }
                ),
                encoding="utf-8",
            )
            data = load_review_round(path)
        self.assertEqual(data["confirmed"], 7)
        self.assertEqual(data["needs_changes"], 2)
        self.assertEqual(data["change_ids"], ["SYN-02", "SYN-05"])


class ScriptReviewAnnotationTests(unittest.TestCase):
    def test_report_carries_round_one_status_and_never_claims_9_confirmed(self) -> None:
        script = _load_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "manual-review-round1.json"
            review.write_text(
                json.dumps(
                    {
                        "round": 1,
                        "reviewer": "synthetic-reviewer",
                        "total": 9,
                        "confirmed": 7,
                        "needs_changes": 2,
                        "change_ids": ["SYN-02", "SYN-05"],
                    }
                ),
                encoding="utf-8",
            )
            code = script.main(
                [
                    "--dataset-dir", str(DATASET),
                    "--out-dir", str(root / "out"),
                    "--review-file", str(review),
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads((root / "out" / "report.json").read_text(encoding="utf-8"))
            markdown = (root / "out" / "report.md").read_text(encoding="utf-8")

        review_meta = report["manual_review"]
        self.assertEqual(review_meta["round"]["confirmed"], 7)
        self.assertEqual(review_meta["round"]["needs_changes"], 2)
        # 数据集自身仍是 pending：人工确认数不能被复核单"倒灌"成 9。
        self.assertEqual(review_meta["confirmed"], 0)
        self.assertIn("待复核数据集", review_meta["label"])
        self.assertIn("round1", markdown)
        self.assertIn("待修订 2 题", markdown)
        self.assertIn("不能把本表当最终结论", markdown)
        self.assertNotIn("人工确认：9 题", markdown)


if __name__ == "__main__":
    unittest.main()
