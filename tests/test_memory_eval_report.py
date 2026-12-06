"""评测报告与真实入口测试。

覆盖：报告标注"待复核数据集"、四种策略同场、伪检索免责声明、
负向对照确实抓到跨 scope 泄漏、硬门逐项落表、脚本落盘 JSON/Markdown、
非法数据集拒绝出榜。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "scripts" / "memory_evaluation.py"
SCRIPT_PATH = ROOT / "scripts" / "eval_memory.py"
DATASET_DIR = ROOT / "tests" / "fixtures" / "synthetic_memory_eval"
MODULE_NAME = "scripts.memory_evaluation"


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
eval_script = _load(SCRIPT_PATH, "memory_eval_script")


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = evaluation.load_corpus(DATASET_DIR / "corpus.json")
        cls.questions = evaluation.load_questions(DATASET_DIR / "questions.json")
        cls.validation = evaluation.validate_dataset(
            cls.corpus, cls.questions, require_all_categories=True
        )
        cls.comparison = evaluation.evaluate_dataset_with_fake_backends(
            cls.corpus, cls.questions
        )
        cls.report = evaluation.build_report(
            cls.validation, cls.comparison, generated_at="2026-11-28T12:00:00+08:00"
        )

    def test_dataset_is_pending_manual_review(self):
        self.assertTrue(self.report["dataset"]["ok"])
        review = self.report["manual_review"]
        self.assertEqual(review["confirmed"], 0)
        self.assertEqual(review["pending"], 9)
        self.assertEqual(review["label"], "待复核数据集")

    def test_all_four_strategies_and_metrics(self):
        runs = {run["name"]: run for run in self.report["runs"]}
        self.assertEqual(set(runs), {"none", "fts", "vector", "hybrid"})
        required = {
            "recall_at_5",
            "mrr_at_5",
            "source_complete_rate",
            "error_injection_rate",
            "stale_misuse_rate",
            "cross_scope_leak_rate",
            "cross_person_misattribution_rate",
            "injected_chars",
            "latency_ms",
            "write_calls",
            "index_latency_ms",
            "read_generation_calls",
            "response_status",
            "response_pass_rate",
        }
        for run in runs.values():
            missing = required - set(run["metrics"])
            self.assertFalse(missing, f"{run['name']} 缺指标 {missing}")
            self.assertNotIn("precision_at_3", run["metrics"])

    def test_report_labels_fake_retrieval(self):
        self.assertEqual(self.report["meta"]["retrieval_backend"], "fake")
        self.assertIn("不代表真实模型", self.report["meta"]["retrieval_notice"])
        self.assertEqual(self.report["meta"]["ground_truth"], "synthetic")

    def test_negative_control_detects_scope_leak(self):
        controls = self.report["negative_controls"]
        self.assertEqual(len(controls), 3)
        for control in controls:
            self.assertTrue(control["detected"], control["strategy"])
            self.assertGreater(control["metrics"]["cross_scope_leak_count"], 0)
        for reference in self.report["scope_on_gate_off_references"]:
            self.assertEqual(reference["metrics"]["cross_scope_leak_count"], 0)

    def test_tracks_and_no_pseudo_quality_gates(self):
        self.assertNotIn("hard_gates", self.report, "不再输出 DECISION 式伪质量门")
        tracks = self.report["tracks"]
        self.assertEqual(tracks["retrieval"]["questions"], 7)
        self.assertEqual(tracks["response"]["questions"], 2)
        self.assertEqual(tracks["response"]["status"], "not_run")
        self.assertIsNone(tracks["response"]["pass_rate"])
        for run in self.report["runs"]:
            self.assertNotIn("gates", run)
        self.assertIn("scope_breakdown", self.report)

    def test_markdown_contains_disclaimer_and_tables(self):
        text = evaluation.render_markdown_report(self.report)
        self.assertIn("待复核数据集", text)
        self.assertIn("不代表真实模型排名", text)
        self.assertIn("Recall@5", text)
        self.assertIn("负向对照", text)
        self.assertIn("| 策略 |", text)

    def test_markdown_title_uses_dataset_question_count(self):
        """题数由数据得出：报告标题跟随输入数据集规模。"""
        report = json.loads(json.dumps(self.report))
        report["dataset"]["stats"]["questions"] = 69
        text = evaluation.render_markdown_report(report)
        first = text.splitlines()[0]
        self.assertIn("69", first)
        self.assertNotIn("82", first)


class IntegrationStatusTests(unittest.TestCase):
    """待集成点必须按真实状态生成，不能留"全部就绪后重跑"的模板句。"""

    def _validation(self):
        corpus = evaluation.load_corpus(DATASET_DIR / "corpus.json")
        questions = evaluation.load_questions(DATASET_DIR / "questions.json")
        return evaluation.validate_dataset(corpus, questions, require_all_categories=True)

    def _run(self, *, backend: str, model: str = "", fingerprint: str = ""):
        metrics = {
            "question": 0,
            "backend": backend,
            "model": model,
            "embedding_fingerprint": fingerprint,
            "recall_at_5": 0.5,
            "mrr_at_5": 0.2,
            "cross_scope_leak_count": 0,
            "stale_in_topk_count": 0,
            "source_complete_rate": 1.0,
            "read_generation_calls": 0,
            "retrieval_questions": 2,
            "response_questions": 0,
            "response_status": "not_run",
            "response_pass_rate": None,
        }
        return evaluation.StrategyRun(
            name="memory-hybrid", scope_filter=True, metrics=metrics, per_question=()
        )

    def test_fake_only_report_says_real_stack_is_not_connected(self):
        report = evaluation.build_report(
            self._validation(),
            {
                "runs": [self._run(backend="fake")],
                "negative_controls": [],
                "gate_off_references": [],
                "backend": "fake",
                "policy": evaluation.EvalPolicy(),
            },
        )
        text = " ".join(report["pending_integration"])
        self.assertIn("真实索引策略：尚未接入", text)
        self.assertIn("真实嵌入：未接入", text)

    def test_connected_real_stack_report_is_written_from_the_real_status(self):
        report = evaluation.build_report(
            self._validation(),
            {
                "runs": [
                    self._run(
                        backend="injected",
                        model="BAAI/bge-small-zh-v1.5",
                        fingerprint="synthetic-fixture-fingerprint",
                    )
                ],
                "negative_controls": [],
                "gate_off_references": [],
                "backend": "real-memory-stack",
                "policy": evaluation.EvalPolicy(),
            },
        )
        text = " ".join(report["pending_integration"])
        self.assertIn("真实索引：已接入", text)
        self.assertIn("真实嵌入：已接入", text)
        self.assertIn("synthetic", text)
        self.assertNotIn("真实索引策略：memory/index.py 就绪后", text)
        self.assertNotIn("真实嵌入：memory/embedding.py 就绪后", text)
        self.assertIn("口径对齐", text)

    def test_policy_mismatch_is_reported_not_hidden(self):
        report = evaluation.build_report(
            self._validation(),
            {
                "runs": [self._run(backend="injected")],
                "negative_controls": [],
                "gate_off_references": [],
                "backend": "real-memory-stack",
                "policy": evaluation.EvalPolicy(vector_floor=0.35),
            },
        )
        text = " ".join(report["pending_integration"])
        self.assertIn("不一致", text)


class ScriptTests(unittest.TestCase):
    def test_script_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = eval_script.main(["--out-dir", tmp])
            self.assertEqual(code, 0)
            report_json = Path(tmp) / "report.json"
            report_md = Path(tmp) / "report.md"
            self.assertTrue(report_json.is_file())
            self.assertTrue(report_md.is_file())
            payload = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["dataset"]["ok"])
            self.assertEqual(payload["dataset"]["stats"]["questions"], 9)
            text = report_md.read_text(encoding="utf-8")
            self.assertIn("待复核数据集", text)
            self.assertIn("FTS＋向量", text)

    def test_script_rejects_broken_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            corpus = json.loads((DATASET_DIR / "corpus.json").read_text(encoding="utf-8"))
            questions = json.loads((DATASET_DIR / "questions.json").read_text(encoding="utf-8"))
            questions["questions"][0]["trusted"] = [{"fact_id": "NOPE", "answer": "x"}]
            (dataset / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
            (dataset / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
            out = Path(tmp) / "out"
            code = eval_script.main(
                ["--dataset-dir", str(dataset), "--out-dir", str(out)]
            )
            self.assertEqual(code, 2)
            payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["dataset"]["ok"])
            self.assertEqual(payload["runs"], [])


if __name__ == "__main__":
    unittest.main()
