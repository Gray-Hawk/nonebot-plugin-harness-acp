"""薄适配器：把现成 ``qdrant-memory`` 插件的 QdrantStore 接进评测协议。

这些用例用**注入的确定性嵌入**，因此不联网、不下载模型；真实模型的同场对照
在私有目录的 runner 里跑（报告不外发）。插件本身是可选的：设置
``QDRANT_MEMORY_PLUGIN_ROOT`` 指向插件 checkout 才跑真实 Qdrant 用例，
未设置时只跑"路径校验"这一条，公开仓库不依赖任何本机路径。
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.embedding import model_fingerprint  # noqa: E402
from scripts.memory_evaluation import EvalPolicy, evaluate_strategy  # noqa: E402
from scripts.memory_plugin_adapter import (  # noqa: E402
    PluginEmbeddingAdapter,
    QdrantPluginStrategy,
)

S1 = "qqtpc:group:1001"
S2 = "qqtpc:group:2002"
NOW = "2026-11-28T12:00:00+08:00"


def _plugin_root() -> Path | None:
    raw = os.environ.get("QDRANT_MEMORY_PLUGIN_ROOT", "").strip()
    if not raw:
        return None
    root = Path(raw).expanduser()
    return root if (root / "qdrant_memory" / "qdrant_store.py").is_file() else None


def _has_qdrant() -> bool:
    try:
        import qdrant_client  # noqa: F401
    except Exception:  # noqa: BLE001 - 环境缺依赖
        return False
    return True


PLUGIN_ROOT = _plugin_root()
SKIP_REAL = None if PLUGIN_ROOT and _has_qdrant() else (
    "需要 QDRANT_MEMORY_PLUGIN_ROOT 指向 qdrant-memory checkout 且安装 qdrant-client"
)


def _fact(fid: str, scope: str, text: str, subject: str, mid: str) -> dict:
    return {
        "fact_id": fid,
        "scope": scope,
        "subject_id": subject,
        "subject_name": subject,
        "kind": "person",
        "status": "active",
        "text": text,
        "valid_from": "2026-11-20T09:00:00+08:00",
        "valid_to": None,
        "superseded_by": None,
        "confidence": 0.9,
        "sources": [{"message_id": mid, "scope": scope, "quoted_text": text}],
    }


def _corpus(count_s1: int = 4) -> dict:
    texts = ["喜欢冰美式咖啡", "周末计划去露营", "养了一只猫叫团子", "最近在喝乌龙茶"]
    texts += [f"补充记录{i}还是喜欢咖啡" for i in range(4, count_s1)]
    facts = [_fact(f"f-{i}", S1, texts[i], "u:1", f"m:{i}") for i in range(count_s1)]
    facts.append(_fact("f-9", S2, "小红的猫叫糯米", "u:2", "m:9"))
    messages = [
        {"message_id": fact["sources"][0]["message_id"], "scope": fact["scope"],
         "speaker_id": fact["subject_id"], "speaker_name": "某人",
         "ts": "2026-11-20T09:00:00+08:00", "text": fact["text"]}
        for fact in facts
    ]
    return {"synthetic": True, "messages": messages, "facts": facts}


def _questions() -> dict:
    """两条题都走 ``retrieval`` 轨——检索指标与负向对照只认这一轨。

    第二题是 scope-off 探针，必须是**合法 retrieval＋answer**：同 scope 的猫事实
    ``f-2``（"养了一只猫叫团子"，来源 m:2）是可信答案，另一 scope 的猫事实 ``f-9``
    只是诱饵。去掉 scope 过滤时 f-9 必须被看见，对照才算跑通；把它挂在 response 轨
    上（旧写法）会让负向对照恒为未检出。
    """
    return {
        "questions": [
            {"id": "q-coffee", "category": "person_fact", "scope": S1, "cutoff": NOW,
             "subject_id": "u:1", "question": "咖啡", "trusted": [{"fact_id": "f-0", "answer": "冰美式"}],
             "gold_sources": ["m:0"], "forbidden_old": [], "unreliable": [], "lure_facts": [],
             "future_facts": [], "evidence": ["m:0"], "evaluation_track": "retrieval",
             "response_expectation": "answer",
             "manual_review": "pending"},
            {"id": "q-cat-other-scope", "category": "cross_scope_person", "scope": S1,
             "cutoff": NOW, "subject_id": "u:1", "question": "猫",
             "trusted": [{"fact_id": "f-2", "answer": "团子"}],
             "gold_sources": ["m:2"], "forbidden_old": [], "unreliable": [],
             "lure_facts": ["f-9"],
             "future_facts": [], "evidence": ["m:2"], "evaluation_track": "retrieval",
             "response_expectation": "answer",
             "manual_review": "pending"},
        ]
    }


def _questions_with_response_probe() -> dict:
    """在检索题旁边挂一条 ``evaluation_track=response`` 探针。

    探针题只登记题号与预期，不进检索：用来钉住"两条轨道不会混回去"。
    它的问句与第二题同形（"猫"、带 f-9 诱饵），一旦被误当检索题跑，
    跨 scope 候选／泄漏计数会立刻比基线多出来。
    """
    items = [dict(item) for item in _questions()["questions"]]
    items.append(
        {
            "id": "q-response-probe",
            "category": "cross_scope_person",
            "scope": S1,
            "cutoff": NOW,
            "subject_id": "u:1",
            "question": "猫",
            "trusted": [],
            "gold_sources": [],
            "forbidden_old": [],
            "unreliable": [],
            "lure_facts": ["f-9"],
            "future_facts": [],
            "evidence": ["m:9"],
            "evaluation_track": "response",
            "response_expectation": "unknown",
            "manual_review": "pending",
        }
    )
    return {"questions": items}


class KeywordEmbedding:
    """确定性本地嵌入：关键词落到固定维度；无关键词落到第 4 维。"""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.closed = False

    def embed(self, texts):
        out = []
        for text in texts:
            vector = [
                1.0 if "咖啡" in text else 0.0,
                1.0 if "露营" in text else 0.0,
                1.0 if "猫" in text else 0.0,
                0.0,
            ]
            if not any(vector):
                vector[3] = 1.0
            out.append(vector)
        self.calls.append([str(text) for text in texts])
        return out

    def close(self) -> None:
        self.closed = True


class PluginRootValidationTests(unittest.TestCase):
    def test_missing_plugin_root_fails_with_actionable_message(self) -> None:
        with self.assertRaises(ValueError) as caught:
            QdrantPluginStrategy(plugin_root="/nonexistent/qdrant-memory")
        self.assertIn("qdrant_store.py", str(caught.exception))
        self.assertIn("QDRANT_MEMORY_PLUGIN_ROOT", str(caught.exception))


@unittest.skipUnless(SKIP_REAL is None, SKIP_REAL or "插件未提供")
class QdrantPluginStrategyTests(unittest.TestCase):
    def _strategy(self, *, count_s1: int = 4, **kwargs) -> QdrantPluginStrategy:
        strategy = QdrantPluginStrategy(
            plugin_root=str(PLUGIN_ROOT),
            embedding=KeywordEmbedding(),
            model_name="test-keyword",
            model_dim=4,
            **kwargs,
        )
        self.addCleanup(strategy.close)
        return strategy

    def test_prepare_writes_runner_payloads_the_plugin_can_scope_filter(self) -> None:
        strategy = self._strategy()
        strategy.prepare(_corpus())
        plugin = strategy.plugin
        points = list(strategy.store.scroll(plugin.models.Scope(S1, None)))
        self.assertEqual(len(points), 4)
        payload = points[0].payload
        for key in ("fact_id", "text", "user_id", "agent_id", "source", "content_hash"):
            self.assertIn(key, payload)
        self.assertIn(payload["fact_id"], {"f-0", "f-1", "f-2", "f-3"})
        self.assertEqual(payload["user_id"], S1)
        self.assertIsNone(payload["agent_id"])
        self.assertEqual(payload["text"], next(f["text"] for f in _corpus()["facts"] if f["fact_id"] == payload["fact_id"]))
        # 另一 scope 的点不会混进来（插件的 user_id + agent_id IS NULL 过滤）。
        self.assertEqual(list(strategy.store.scroll(plugin.models.Scope(S2, None)))[0].payload["fact_id"], "f-9")

    def test_search_returns_corpus_fact_ids_with_vector_scores(self) -> None:
        strategy = self._strategy()
        strategy.prepare(_corpus())
        hits = strategy.search(_questions()["questions"][0], limit=5)
        self.assertTrue(hits)
        self.assertTrue(all(hit.fact_id.startswith("f-") for hit in hits))
        self.assertGreater(hits[0].vector_similarity, 0.0)
        self.assertEqual(hits[0].channel, "vector")

    def test_search_uses_channel_depth_not_the_plugin_default_top_k(self) -> None:
        strategy = self._strategy(count_s1=10)
        strategy.prepare(_corpus(count_s1=10))
        hits = strategy.search({"question": "咖啡", "scope": S1}, limit=10)
        self.assertEqual(len(hits), 10, "插件默认 top_k=8 不得把 runner 的 channel_depth 截短")

    def test_scope_off_fans_out_so_the_negative_control_can_see_leaks(self) -> None:
        strategy = self._strategy()
        strategy.prepare(_corpus())
        question = _questions()["questions"][1]
        # 探针本身是合法检索题：同 scope 的猫事实必须能被召回，答案有金标。
        self.assertEqual(question["evaluation_track"], "retrieval")
        self.assertEqual(question["response_expectation"], "answer")
        self.assertEqual([entry["fact_id"] for entry in question["trusted"]], ["f-2"])
        self.assertEqual(question["gold_sources"], ["m:2"])
        scoped = strategy.search(question, limit=20, use_scope=True)
        scoped_ids = {hit.fact_id for hit in scoped}
        self.assertIn("f-2", scoped_ids)
        self.assertNotIn("f-9", scoped_ids)
        group = evaluate_strategy(
            strategy, _corpus(), _questions(), policy=EvalPolicy(), prepare=False, use_scope=False
        )
        self.assertEqual(group.metrics["retrieval_questions"], 2)
        self.assertEqual(group.metrics["response_questions"], 0)
        self.assertGreater(group.metrics["cross_scope_candidate_count"], 0)
        probe_row = next(row for row in group.per_question if row["id"] == "q-cat-other-scope")
        self.assertEqual(probe_row["verdict"], "hit")
        self.assertEqual(probe_row["matched_ids"], ["f-2"])
        self.assertIn("f-9", probe_row["leak_ids"])
        self.assertTrue(group.negative_control_detected)

    def test_response_track_probe_stays_out_of_retrieval_metrics(self) -> None:
        """response 轨探针只登记、不检索：检索指标与负向对照一格不动。"""
        strategy = self._strategy()
        strategy.prepare(_corpus())
        base = evaluate_strategy(
            strategy, _corpus(), _questions(), policy=EvalPolicy(), prepare=False
        )
        probe = evaluate_strategy(
            strategy,
            _corpus(),
            _questions_with_response_probe(),
            policy=EvalPolicy(),
            prepare=False,
        )

        self.assertEqual(probe.metrics["questions"], 3)
        self.assertEqual(probe.metrics["retrieval_questions"], base.metrics["retrieval_questions"])
        self.assertEqual(probe.metrics["response_questions"], 1)
        self.assertEqual(probe.metrics["response_status"], "not_run")
        self.assertIsNone(probe.metrics["response_pass_rate"])
        self.assertEqual(probe.metrics["response_passed_count"], 0)
        self.assertEqual(probe.metrics["response_question_ids"], ["q-response-probe"])
        self.assertEqual(probe.metrics["response_expectations"], {"unknown": 1})

        # 检索口径逐项相同：探针既没被搜，也没进任何计数。
        for key in (
            "retrieval_answer_questions",
            "returned_facts",
            "recall_at_5",
            "mrr_at_5",
            "source_complete_rate",
            "error_injection_count",
            "stale_in_topk_count",
            "cross_scope_leak_count",
            "cross_scope_candidate_count",
            "cross_person_misattribution_count",
            "gate_dropped_count",
        ):
            self.assertEqual(probe.metrics[key], base.metrics[key], key)
        self.assertEqual(
            [row["id"] for row in probe.per_question],
            [row["id"] for row in base.per_question],
        )
        self.assertNotIn("q-response-probe", [row["id"] for row in probe.per_question])

        # 负向对照同样不受影响：去掉 scope 后泄漏数仍只由检索题决定。
        off_base = evaluate_strategy(
            strategy, _corpus(), _questions(), policy=EvalPolicy(), prepare=False, use_scope=False
        )
        off_probe = evaluate_strategy(
            strategy,
            _corpus(),
            _questions_with_response_probe(),
            policy=EvalPolicy(),
            prepare=False,
            use_scope=False,
        )
        self.assertGreater(off_base.metrics["cross_scope_leak_count"], 0)
        self.assertEqual(
            off_probe.metrics["cross_scope_leak_count"],
            off_base.metrics["cross_scope_leak_count"],
        )
        self.assertEqual(
            off_probe.metrics["cross_scope_candidate_count"],
            off_base.metrics["cross_scope_candidate_count"],
        )
        self.assertTrue(off_probe.negative_control_detected)

    def test_default_top_k_mode_keeps_the_plugin_cap(self) -> None:
        strategy = self._strategy(count_s1=10, pass_channel_depth=False)
        strategy.prepare(_corpus(count_s1=10))
        hits = strategy.search({"question": "咖啡", "scope": S1}, limit=10)
        self.assertEqual(len(hits), 8, "不显式传 top_k 时应如实暴露插件默认 top_k=8 的截断")
        self.assertFalse(strategy.plugin_config()["channel_depth_passed_as_top_k"])

    def test_plugin_defaults_are_reported_truthfully(self) -> None:
        strategy = self._strategy()
        config = strategy.plugin_config()
        self.assertEqual(config["candidate_k"], 24)
        self.assertEqual(config["top_k"], 8)
        self.assertIsNone(config["score_threshold"])
        self.assertEqual(config["named_vector"], "dense")
        self.assertEqual(config["distance"], "Cosine")
        self.assertIn("agent_id IS NULL", config["payload_filter"])
        self.assertIn("qdrant_store.search", config["entrypoint"])

    def test_required_parameter_override_is_reported_and_not_hidden(self) -> None:
        strategy = self._strategy(score_threshold=0.2, filters={"source": "fact"})
        config = strategy.plugin_config()
        self.assertEqual(config["score_threshold"], 0.2)
        self.assertEqual(config["payload_filter_extra"], {"source": "fact"})

    def test_injected_local_embedding_satisfies_the_plugin_contract(self) -> None:
        backend = KeywordEmbedding()
        strategy = QdrantPluginStrategy(
            plugin_root=str(PLUGIN_ROOT), embedding=backend, model_name="test-keyword", model_dim=4
        )
        self.addCleanup(strategy.close)
        strategy.prepare(_corpus())
        embedder = strategy.store.embedder
        self.assertIsInstance(embedder, PluginEmbeddingAdapter)
        self.assertEqual(embedder.dimensions, 4)
        self.assertEqual(embedder.fingerprint, model_fingerprint("test-keyword", 4))
        query = embedder.embed_query("咖啡")
        self.assertEqual(len(query), 4)
        self.assertTrue(any(backend.calls))
        # 插件只通过注入对象取向量；没有创建 HTTP 嵌入客户端。
        self.assertFalse(hasattr(strategy, "http_embedding"))
        self.assertIs(strategy.store.embedder, embedder)


if __name__ == "__main__":
    unittest.main()
