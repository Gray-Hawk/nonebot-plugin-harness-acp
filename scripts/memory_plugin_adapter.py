"""薄适配：把现成 ``qdrant-memory`` 插件的向量 ``QdrantStore`` 接进评测 runner。

只做三件事，不复制插件：把 runner 语料写成插件 point payload；把插件检索结果
映射回 ``RetrievedFact``；把本地 FastEmbed 包成插件要求的嵌入协议。cutoff、scope
复核、来源完整性与空置门仍由 runner 统一执行；插件没有 FTS／RRF，这里也不补。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from nonebot_plugin_harness_acp.memory.embedding import DEFAULT_MODEL_NAME, EmbeddingWorker, FastEmbedBackend, model_fingerprint
from scripts.memory_evaluation import RetrievalStrategy, RetrievedFact, _LoopRunner, _fact_sources

DEFAULT_COLLECTION = "longterm_memory_eval"
_ENTRY = Path("qdrant_memory") / "qdrant_store.py"


def _load_plugin(root: Path) -> SimpleNamespace:
    entry = root / _ENTRY
    if not entry.is_file():
        raise ValueError(
            f"插件 checkout 不可用：{entry} 不存在；请用 QDRANT_MEMORY_PLUGIN_ROOT "
            "指向 qdrant-memory（对照 commit c85d2bc）"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from qdrant_memory import config as plugin_config
    from qdrant_memory import models, qdrant_store

    return SimpleNamespace(config=plugin_config, models=models, store=qdrant_store, root=root)


class PluginEmbeddingAdapter:
    """插件 EmbeddingProvider 协议；只走注入的本地后端，不建 HTTP 客户端。"""

    def __init__(self, worker: EmbeddingWorker, loop: _LoopRunner, *, model_name: str, dimensions: int):
        self._worker, self._loop = worker, loop
        self.dimensions = int(dimensions)
        self.fingerprint = model_fingerprint(model_name, self.dimensions)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._loop.submit(self._worker.embed([str(text) for text in texts]))

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class QdrantPluginStrategy(RetrievalStrategy):
    """把一个外部 ``qdrant-memory`` checkout 作为向量-only 策略接入同场评测。"""

    name = "qdrant-plugin"
    synthetic_backend = False
    use_relevance_gate = True
    supports_negative_control = True
    description = "现成 qdrant-memory 插件 QdrantStore（向量-only，无 FTS/RRF）＋注入本地嵌入"

    def __init__(self, *, plugin_root: str | Path, embedding: Any = None,
                 model_name: str = DEFAULT_MODEL_NAME, model_dim: int = 512,
                 data_dir: str | Path | None = None, keep_data: bool = False,
                 timeout_seconds: float = 10.0, cache_dir: str | None = None,
                 threads: int | None = None, collection: str = DEFAULT_COLLECTION,
                 score_threshold: float | None = None, filters: Mapping[str, Any] | None = None,
                 pass_channel_depth: bool = True):
        self.plugin = _load_plugin(Path(plugin_root).expanduser().resolve())
        self.store = self.embedder = self._worker = self._loop = None
        self._backend, self._model_name, self._model_dim = embedding, str(model_name), int(model_dim)
        self._given = Path(data_dir).expanduser().resolve() if data_dir else None
        self._data_dir, self._owns_dir, self._keep = self._given, False, bool(keep_data)
        self._timeout, self._cache_dir, self._threads = float(timeout_seconds), cache_dir, threads
        self._collection = str(collection)
        self._filters = dict(filters) if filters else None
        self._score_threshold = score_threshold
        self._pass_depth = bool(pass_channel_depth)
        self._cfg = self._build_config("<unprepared>/qdrant")
        self._ids, self._scopes, self._index_latency, self._write_calls = set(), (), [], 0

    def _build_config(self, path: str) -> dict:
        cfg = self.plugin.config.merge(self.plugin.config.DEFAULTS, {
            "scope": {"user_id": "eval-scope", "agent_id": None},
            "qdrant": {"mode": "embedded", "path": path, "collection": self._collection},
            "embedding": {"mode": "plugin", "provider": "openai-compatible", "model": self._model_name,
                          "base_url": "http://127.0.0.1:9/v1", "dimensions": self._model_dim,
                          "distance": "Cosine"},
            "search": {"mode": "dense", "min_score": self._score_threshold},
        })
        self.plugin.config.validate(cfg)
        return cfg

    def plugin_config(self) -> dict:
        """插件检索路径的**真实**参数；任何覆盖都单列，不藏在适配器里。"""
        cfg = self._cfg
        filters = self._filters or {}
        extra = "".join(f" AND {key} == {value!r}" for key, value in sorted(filters.items()))
        scope = self.plugin.models.Scope("<scope>", None).as_dict()
        return {
            "plugin_root": str(self.plugin.root),
            "collection": cfg["qdrant"]["collection"],
            "entrypoint": "qdrant_store.search -> client.query_points(using='dense')",
            "named_vector": "dense",
            "distance": cfg["embedding"]["distance"],
            "candidate_k": cfg["search"]["candidate_k"],
            "top_k": cfg["search"]["top_k"],
            "score_threshold": cfg["search"]["min_score"],
            "payload_filter": f"user_id == <canonical scope> AND agent_id IS NULL{extra} ({scope})",
            "payload_filter_extra": filters,
            "embedding": "injected local backend; plugin HTTPEmbeddingProvider not constructed",
            "write_path": "one batch upsert (plugin native)",
            "channel_depth_passed_as_top_k": self._pass_depth,
        }

    def prepare(self, corpus: Mapping[str, Any]) -> None:
        self.close()
        if self._given is None:
            self._data_dir, self._owns_dir = Path(tempfile.mkdtemp(prefix="qdrant-plugin-eval-")), True
        else:
            self._data_dir, self._owns_dir = self._given, False
            self._data_dir.mkdir(parents=True, exist_ok=True)
        self._cfg = self._build_config(str(self._data_dir / "qdrant"))
        backend = self._backend or FastEmbedBackend(
            self._model_name, cache_dir=self._cache_dir, threads=self._threads
        )
        self._worker = EmbeddingWorker(backend, timeout_seconds=self._timeout, dim=self._model_dim)
        self._loop = _LoopRunner()
        self.embedder = PluginEmbeddingAdapter(
            self._worker, self._loop, model_name=self._model_name, dimensions=self._model_dim
        )
        self.store = self.plugin.store.QdrantStore(
            self.plugin.store.build_client(self._cfg), self._cfg, self.embedder
        )
        self.store.initialize(create=True, reset=self.store.client.collection_exists(self._collection))

        records, ids, scopes = [], set(), set()
        for fact in corpus.get("facts") or ():
            fid = str((fact or {}).get("fact_id") or "").strip()
            scope_name = str((fact or {}).get("scope") or "").strip()
            if (not fid or not scope_name or str(fact.get("status") or "active") != "active"
                    or fact.get("superseded_by") or not _fact_sources(fact)):
                continue
            scope = self.plugin.models.Scope(scope_name, None)
            item = self.plugin.models.payload(
                text=str(fact.get("text") or ""), scope=scope, source="fact",
                metadata={"fact_id": fid, "subject_id": fact.get("subject_id"), "kind": fact.get("kind"),
                          "valid_from": fact.get("valid_from"), "valid_to": fact.get("valid_to"),
                          "sources": [dict(source) for source in _fact_sources(fact)]},
            )
            item["fact_id"] = fid
            records.append((self.plugin.models.point_id(scope, "fact", fid), item))
            ids.add(fid)
            scopes.add(scope_name)
        started = time.perf_counter()
        if records:
            self.store.upsert(records)
        self._index_latency.append(round((time.perf_counter() - started) * 1000.0, 3))
        self._write_calls = 1 if records else 0
        self._ids, self._scopes = ids, tuple(sorted(scopes))

    def search(self, question: Mapping[str, Any], *, limit: int,
               use_scope: bool = True) -> Sequence[RetrievedFact]:
        query = str(question.get("question") or "").strip()
        depth = max(1, int(limit))
        if not query or self.store is None:
            return []
        scope_name = str(question.get("scope") or "").strip()
        scopes = [scope_name] if use_scope else list(self._scopes)
        if use_scope and not scope_name:
            return []
        best: dict[str, float] = {}
        for scope in scopes:
            for point in self.store.search(
                query, self.plugin.models.Scope(scope, None), filters=self._filters,
                top_k=depth if self._pass_depth else None,
            ):
                fact_id = str((point.payload or {}).get("fact_id") or "").strip()
                if fact_id:
                    best[fact_id] = max(best.get(fact_id, 0.0), float(point.score))
        hits = [RetrievedFact(fact_id=fid, score=score, vector_similarity=score, channel="vector")
                for fid, score in best.items()]
        hits.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return hits[:depth]

    def stats(self) -> Mapping[str, Any]:
        return {
            "write_calls": self._write_calls,
            "index_latency_ms": list(self._index_latency),
            "read_generation_calls": 0,
            "facts_indexed": len(self._ids),
            "model": self._model_name,
            "embedding_fingerprint": self.embedder.fingerprint if self.embedder else "",
            "plugin": self.plugin_config(),
        }

    def close(self) -> None:
        worker, loop, store = self._worker, self._loop, self.store
        directory, owns, keep = self._data_dir, self._owns_dir, self._keep
        self._worker = self._loop = self.store = self.embedder = None
        self._ids, self._scopes, self._index_latency = set(), (), []
        if worker is not None and loop is not None:
            with suppress(Exception): loop.submit(worker.close(), timeout=max(self._timeout, 5.0))
        if store is not None:
            with suppress(Exception): store.close()
        if loop is not None:
            with suppress(Exception): loop.stop()
        if owns and directory is not None and not keep:
            shutil.rmtree(directory, ignore_errors=True)
        self._data_dir = self._given
