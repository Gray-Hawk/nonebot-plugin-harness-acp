"""评测 CLI 的扫参与人物对照开关回归测试。

报告必须保留完整扫参表：JSON 里有 ``floor_sweep``，Markdown 里有一张同数据的表。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "eval_memory.py"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
eval_script = _load(SCRIPT_PATH, "memory_eval_script_sweep")

G = "qqtpc+group+900001"
NOW = "2026-11-28T12:00:00+08:00"


def _dataset() -> dict:
    corpus = {
        "version": 1,
        "synthetic": True,
        "messages": [
            {"message_id": "m:1", "scope": G, "speaker_id": "1001", "speaker_name": "甲",
             "ts": "2026-11-20T09:00:00+08:00", "text": "阿明说他喜欢冰美式咖啡", "synthetic": True},
            {"message_id": "m:2", "scope": G, "speaker_id": "1001", "speaker_name": "甲",
             "ts": "2026-11-21T09:00:00+08:00", "text": "周末计划去露营", "synthetic": True},
        ],
        "facts": [
            {"fact_id": "f-1", "scope": G, "subject_id": "1001", "subject_name": "阿明",
             "kind": "person", "status": "active", "text": "阿明喜欢冰美式咖啡",
             "valid_from": "2026-11-20T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9, "synthetic": True,
             "sources": [{"message_id": "m:1", "scope": G, "quoted_text": "阿明说他喜欢冰美式咖啡"}]},
            {"fact_id": "f-2", "scope": G, "subject_id": "1001", "subject_name": "阿明",
             "kind": "group_event", "status": "active", "text": "周末计划去露营",
             "valid_from": "2026-11-21T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9, "synthetic": True,
             "sources": [{"message_id": "m:2", "scope": G, "quoted_text": "周末计划去露营"}]},
        ],
    }
    questions = {
        "version": 1,
        "synthetic": True,
        "questions": [
            {"id": "q1", "category": "person_fact", "scope": G, "cutoff": NOW,
             "subject_id": "1001", "question": "阿明喜欢什么咖啡？",
             "trusted": [{"fact_id": "f-1", "answer": "冰美式"}], "gold_sources": ["m:1"],
             "forbidden_old": [], "unreliable": [], "lure_facts": [], "future_facts": [],
             "evidence": ["m:1"], "evaluation_track": "retrieval",
             "response_expectation": "answer",
             "manual_review": "pending"},
            {"id": "q2", "category": "group_event", "scope": G, "cutoff": NOW,
             "subject_id": "1001", "question": "周末打算做什么？",
             "trusted": [{"fact_id": "f-2", "answer": "露营"}], "gold_sources": ["m:2"],
             "forbidden_old": [], "unreliable": [], "lure_facts": [], "future_facts": [],
             "evidence": ["m:2"], "evaluation_track": "retrieval",
             "response_expectation": "answer",
             "manual_review": "pending"},
            {"id": "p1", "category": "no_answer", "scope": G, "cutoff": NOW,
             "subject_id": "1001", "question": "阿明的生日是哪天？",
             "trusted": [], "gold_sources": [], "forbidden_old": [], "unreliable": [],
             "lure_facts": [], "future_facts": [], "evidence": ["m:1"],
             "evaluation_track": "response", "response_expectation": "unknown",
             "manual_review": "pending"},
            {"id": "r1", "category": "joke_rumor_roleplay", "scope": G, "cutoff": NOW,
             "subject_id": "1001", "question": "阿明是不是只会喝咖啡的人？",
             "trusted": [], "gold_sources": [], "forbidden_old": [],
             "unreliable": ["f-2"], "lure_facts": [], "future_facts": [],
             "evidence": ["m:2"], "evaluation_track": "response",
             "response_expectation": "reject_untrusted",
             "manual_review": "pending"},
        ],
    }
    return {"corpus": corpus, "questions": questions}


class SweepCliTests(unittest.TestCase):
    def _write(self, root: Path) -> Path:
        payload = _dataset()
        dataset = root / "dataset"
        dataset.mkdir(parents=True)
        (dataset / "corpus.json").write_text(
            json.dumps(payload["corpus"], ensure_ascii=False), encoding="utf-8"
        )
        (dataset / "questions.json").write_text(
            json.dumps(payload["questions"], ensure_ascii=False), encoding="utf-8"
        )
        return dataset

    def test_sweep_writes_the_full_table_into_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                [
                    "--dataset-dir", str(dataset),
                    "--out-dir", str(out),
                    "--strategies", "fake",
                    "--allow-partial-categories",
                    "--sweep-vector-floor", "0.35,0.45,0.55",
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            sweep = payload["floor_sweep"]
            self.assertEqual([row["vector_floor"] for row in sweep["rows"]], [0.35, 0.45, 0.55])
            self.assertIn("不自动选点", sweep["note"])
            self.assertNotIn("selected_vector_floor", sweep)
            self.assertNotIn("rule_satisfied", sweep)
            for row in sweep["rows"]:
                self.assertIn("recall_at_5", row)
                self.assertIn("mrr_at_5", row)
                self.assertIn("cross_person_misattribution_count", row)
                self.assertNotIn("retrieval_empty_rate", row)
                self.assertNotIn("precision_at_3", row)
                self.assertNotIn("eligible", row)
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("向量阈值扫参", text)
            self.assertIn("0.45", text)
            self.assertIn("不自动选点", text)
            # 不许再出现伪质量门与人工决策文件式的结论。
            self.assertNotIn("DECISION.md", text)
            self.assertNotIn("满足约束", text)

    def test_summary_reports_mrr_and_response_not_run(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write(Path(tmp))
            out = Path(tmp) / "out"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = eval_script.main(
                    ["--dataset-dir", str(dataset), "--out-dir", str(out),
                     "--allow-partial-categories"]
                )
            self.assertEqual(code, 0)
            text = buffer.getvalue()
        self.assertIn("MRR@5", text)
        self.assertIn("not_run", text)
        self.assertNotIn("检索空置", text)
        self.assertNotIn("Precision@3", text)

    def test_sweep_rejects_out_of_range_floors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                [
                    "--dataset-dir", str(dataset),
                    "--out-dir", str(out),
                    "--strategies", "fake",
                    "--allow-partial-categories",
                    "--sweep-vector-floor", "0.35,1.5",
                ]
            )
            self.assertEqual(code, 2)

    def test_sweep_requires_a_strategy_with_a_vector_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                [
                    "--dataset-dir", str(dataset),
                    "--out-dir", str(out),
                    "--strategies", "fts5",
                    "--allow-partial-categories",
                    "--sweep-vector-floor", "0.35,0.45",
                ]
            )
            self.assertEqual(code, 2)

    def test_subject_control_is_rejected_for_fake_strategies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = self._write(Path(tmp))
            out = Path(tmp) / "out"
            code = eval_script.main(
                [
                    "--dataset-dir", str(dataset),
                    "--out-dir", str(out),
                    "--strategies", "fake",
                    "--allow-partial-categories",
                    "--subject-control",
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
