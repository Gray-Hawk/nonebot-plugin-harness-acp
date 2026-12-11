"""嵌入式 Qdrant Edge 派生索引：scope 过滤、upsert／delete／search、指纹与影子重建。

Qdrant Edge 只是可重建的派生索引；权威事实仍在 SQLite。因此：

* 索引未就绪或指纹不符时必须关闭式失败（fail-closed），调用方空置召回；
* 状态不可信（``index_state.json`` 损坏，或缺失但磁盘仍有 generation）时既不删除
  generation、也不新建空索引冒充可用，恢复只走显式 ``rebuild``；
* 每次向量查询都显式带 ``SearchParams(exact=True)``，不吃默认（HNSW）路径；
* 重建写新的 generation 目录，全部成功后才原子切换 ``index_state.json``，失败保留旧索引；
* 旧 generation 只在该代读者全部离开后回收，绝不在读者还在查询时被删。

一个数据目录的结构::

    <root>/index_state.json        # 活动 generation、指纹、维度（原子替换）
    <root>/facts_0001/             # 一个 generation = 一个 EdgeShard 目录
    <root>/facts_0002/             # 影子重建产物，切换成功后成为活动代
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "FactIndex",
    "FactIndexError",
    "IndexFingerprintMismatch",
    "IndexStateError",
]

_POINT_NAMESPACE = uuid.UUID("3f6f0f7e-3d2a-4a4b-8f31-5f0f3f9f0a11")
_STATE_FILE = "index_state.json"
_GENERATION_PREFIX = "facts_"
_GENERATION_PATTERN = re.compile(r"^facts_(\d{4,})$")
_VECTOR_NAME = "embedding"
_UPSERT_BATCH = 256

# 可选依赖懒加载：宿主 venv 没装 qdrant-edge-py 时，本模块仍可 import，
# 只有真正要用索引时才 IndexStateError（fail-closed）。
_EDGE_MODULE: Any = None


class FactIndexError(RuntimeError):
    """索引层错误的基类。"""


class IndexStateError(FactIndexError):
    """索引尚未就绪或状态不可用：调用方必须空置召回。"""


class IndexFingerprintMismatch(FactIndexError):
    """嵌入指纹与活动索引不一致：必须重建，不能混用向量。"""


def _point_id(fact_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"fact:{fact_id}"))


def _tree_files(root: Path) -> list[tuple[str, int]]:
    """目录下所有文件 ``(相对路径, 字节数)``；读不到的条目跳过而不是猜。"""
    try:
        paths = sorted(root.rglob("*"))
    except OSError:
        return []
    files: list[tuple[str, int]] = []
    for path in paths:
        try:
            if path.is_file():
                files.append((str(path.relative_to(root)), path.stat().st_size))
        except OSError:
            continue
    return files


def _flatten_manifest(manifest: Any) -> dict[str, Any]:
    """把 Edge 的 per-segment manifest 摊平成 ``segments/<段>/相对路径 → 版本``。

    Edge 的 manifest 键相对**段目录**，这里统一加 ``segments/`` 前缀，与
    ``<generation>/…`` 的磁盘相对路径同一口径，便于缺件对比。
    """
    flat: dict[str, Any] = {}
    if not isinstance(manifest, Mapping):
        return flat
    for segment, payload in manifest.items():
        versions = payload.get("file_versions") if isinstance(payload, Mapping) else None
        if not isinstance(versions, Mapping):
            continue
        for rel, version in versions.items():
            flat[f"segments/{segment}/{rel}"] = version
    return flat


def _load_edge() -> Any:
    """懒加载 ``qdrant_edge``；缺依赖时给出可读的关闭式错误。"""
    global _EDGE_MODULE
    if _EDGE_MODULE is not None:
        return _EDGE_MODULE
    try:
        import qdrant_edge as edge  # noqa: PLC0415 - 可选依赖隔离
    except Exception as exc:  # noqa: BLE001 - 依赖缺失
        raise IndexStateError(
            "qdrant-edge-py is not installed (pip install 'qdrant-edge-py>=0.9.0,<1')"
        ) from exc
    _EDGE_MODULE = edge
    return edge


class _Generation:
    """一代索引目录 ＋ 在读读者计数（用于延迟回收旧代）。"""

    __slots__ = ("name", "shard", "readers", "retired")

    def __init__(self, name: str, shard: Any) -> None:
        self.name = name
        self.shard = shard
        self.readers = 0
        self.retired = False

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"_Generation(name={self.name!r}, readers={self.readers}, retired={self.retired})"


class FactIndex:
    """一个数据目录对应一个活动 generation（Qdrant Edge shard）。"""

    def __init__(self, data_dir: Path | str) -> None:
        self._root = Path(data_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._state_path = self._root / _STATE_FILE
        self._lock = threading.RLock()
        # 重建只和重建互斥；读取路径永不排队等重建（设计 §7）。
        self._rebuild_lock = threading.Lock()
        self._generation: _Generation | None = None
        self._state, self._state_problem = self._read_state()
        self._sweep_orphan_generations()

    # ------------------------------------------------------------------ state
    def _read_state(self) -> tuple[dict[str, Any] | None, str | None]:
        """读取 ``index_state.json``，返回 ``(state, problem)``。

        ``problem`` 非空表示状态**不可信**：文件损坏、结构残缺，或文件缺失但磁盘上
        仍有 generation 目录。此时绝不能把“没有活动代”当作批量删除／自举空索引的
        依据（那会让召回悄悄变空），只能由显式 :meth:`rebuild` 恢复。
        """
        if self._state_path.is_file():
            try:
                raw = self._state_path.read_bytes()
            except OSError as exc:
                return None, (
                    f"index state file is corrupt ({type(exc).__name__}); "
                    "refusing to serve or bootstrap an empty index (run rebuild to recover)"
                )
            return self._state_from_bytes(raw)
        if self._state_path.exists():
            return None, (
                "index state file is corrupt (not a regular file); "
                "refusing to serve or bootstrap an empty index (run rebuild to recover)"
            )
        generations = self._generation_names()
        if generations:
            return None, (
                "index state file is missing but generation(s) exist on disk: "
                f"{', '.join(generations)}; "
                "refusing to bootstrap an empty index (run rebuild to recover)"
            )
        return None, None

    def _state_from_bytes(self, raw: bytes) -> tuple[dict[str, Any] | None, str | None]:
        """解析 ``index_state.json`` 的原始字节；损坏／残缺一律不可信。"""
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return None, (
                f"index state file is corrupt ({type(exc).__name__}); "
                "refusing to serve or bootstrap an empty index (run rebuild to recover)"
            )
        if not self._trusted_state(payload):
            return None, (
                "index state file is corrupt (incomplete collection/fingerprint/vector_size); "
                "refusing to serve or bootstrap an empty index (run rebuild to recover)"
            )
        return payload, None

    @staticmethod
    def _trusted_state(raw: Any) -> bool:
        """状态是否足以描述一个可用的 generation（只有可信状态才允许判孤儿）。"""
        if not isinstance(raw, dict):
            return False
        collection = raw.get("collection")
        fingerprint = raw.get("fingerprint")
        vector_size = raw.get("vector_size")
        return (
            isinstance(collection, str)
            and bool(collection.strip())
            and isinstance(fingerprint, str)
            and bool(fingerprint.strip())
            and isinstance(vector_size, int)
            and not isinstance(vector_size, bool)
            and vector_size > 0
        )

    def _generation_names(self) -> list[str]:
        """磁盘上现存 generation 目录名（排序后的快照）。"""
        try:
            children = list(self._root.iterdir())
        except OSError:
            return []
        return sorted(
            child.name
            for child in children
            if child.is_dir() and _GENERATION_PATTERN.match(child.name)
        )

    def _require_state(self) -> dict[str, Any]:
        """返回可信 state；不可信时按原因关闭式失败。调用方需持有 ``_lock``。"""
        state = self._state
        if state is None:
            raise IndexStateError(self._state_problem or "index is not initialised")
        return state

    def _save_state(self, state: Mapping[str, Any]) -> None:
        payload = json.dumps(dict(state), ensure_ascii=False, sort_keys=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._state_path)
        self._state = dict(state)
        self._state_problem = None

    @property
    def active_collection(self) -> str:
        with self._lock:
            return str(self._require_state()["collection"])

    @property
    def fingerprint(self) -> str | None:
        with self._lock:
            return None if self._state is None else str(self._state.get("fingerprint") or "")

    @property
    def vector_size(self) -> int | None:
        with self._lock:
            return None if self._state is None else int(self._state.get("vector_size") or 0)

    # ------------------------------------------------------------- generations
    def _generation_dir(self, name: str) -> Path:
        text = str(name or "").strip()
        if not text or "/" in text or "\\" in text or text in {".", ".."}:
            raise IndexStateError(f"invalid generation name: {name!r}")
        return self._root / text

    def _sweep_orphan_generations(self) -> None:
        """启动时回收没有被 ``index_state.json`` 引用的 generation 目录。

        这是唯一“确定本进程没有任何在读读者”的回收点，但**前提是 state 可信**：
        文件损坏／缺失时 ``active`` 为空，此时若照样删 ``facts_####`` 就等于把唯一的
        旧索引删掉、再让空索引冒充可用。因此不可信状态一律不动磁盘，恢复交给显式
        :meth:`rebuild`（成功原子切换后，下一次可信启动才会回收旧代）。

        活动代目录本身不存在时同样不回收：这既可能是旧内核迁移（state 指向的目录
        已不存在），也可能是损坏，不能据此判定“其它代都是孤儿”。
        """
        if self._state is None or self._state_problem is not None:
            return
        active = str(self._state["collection"])
        try:
            active_dir = self._generation_dir(active)
        except IndexStateError:
            return
        if not active_dir.is_dir():
            return
        for name in self._generation_names():
            if name == active:
                continue
            shutil.rmtree(self._root / name, ignore_errors=True)

    def _edge_config(self, vector_size: int) -> Any:
        edge = _load_edge()
        return edge.EdgeConfig(
            vectors={_VECTOR_NAME: edge.EdgeVectorParams(size=int(vector_size), distance=edge.Distance.Cosine)}
        )

    @staticmethod
    def _create_indexes(shard: Any) -> None:
        """scope 与 subject_id 都要落在 Edge 原生 payload 索引上。"""
        edge = _load_edge()
        for field in ("scope", "subject_id"):
            shard.update(edge.UpdateOperation.create_field_index(field, edge.PayloadSchemaType.Keyword))

    def _require_generation(self) -> _Generation:
        """返回活动 generation，必要时从磁盘打开。调用方需持有 ``_lock``。"""
        state = self._require_state()
        if self._generation is not None:
            return self._generation
        name = str(state["collection"])
        path = self._generation_dir(name)
        if not path.is_dir():
            raise IndexStateError(f"active collection {name} is missing")
        edge = _load_edge()
        try:
            shard = edge.EdgeShard.load(
                str(path), self._edge_config(int(state.get("vector_size") or 0))
            )
        except Exception as exc:  # noqa: BLE001 - 打开失败即空置
            raise IndexStateError(f"cannot open edge shard {name}: {type(exc).__name__}") from exc
        self._generation = _Generation(name, shard)
        return self._generation

    def _active_generation(self) -> _Generation:
        with self._lock:
            return self._require_generation()

    def _retire(self, generation: _Generation) -> None:
        """标记退休；没有在读读者时立刻回收。调用方需持有 ``_lock``。"""
        generation.retired = True
        if generation.readers <= 0:
            self._dispose(generation)

    def _dispose(self, generation: _Generation) -> None:
        """关闭并回收一代；活动代的目录永不删除。调用方需持有 ``_lock``。"""
        try:
            generation.shard.close()
        except Exception:  # noqa: BLE001 - 关闭失败不再抛出
            pass
        if self._generation is generation:
            self._generation = None
        active = str(self._state["collection"]) if self._state else ""
        if generation.name and generation.name != active:
            try:
                path = self._generation_dir(generation.name)
            except IndexStateError:
                return
            shutil.rmtree(path, ignore_errors=True)

    def _next_generation_number(self, previous: Mapping[str, Any] | None) -> int:
        highest = int(previous.get("generation") or 0) if previous else 0
        try:
            children = list(self._root.iterdir())
        except OSError:
            children = []
        for child in children:
            if not child.is_dir():
                continue
            matched = _GENERATION_PATTERN.match(child.name)
            if matched:
                highest = max(highest, int(matched.group(1)))
        return highest + 1

    def close(self) -> None:
        """关闭活动 generation；可重复调用。活动目录保留在磁盘上。"""
        with self._lock:
            generation = self._generation
            self._generation = None
            if generation is not None:
                self._retire(generation)

    # ----------------------------------------------------------- maintenance
    def flush(self) -> None:
        """把活动代的 WAL 落盘（维护／备份边界用）。

        没有可信 state 或活动代时**关闭式失败**：备份方必须知道“这次 flush 没有
        真的发生”，不能拿一个可能没落盘的目录当一致快照。
        """
        with self._lock:
            generation = self._require_generation()
            self._flush(generation)

    @staticmethod
    def _state_divergence(cached: Mapping[str, Any], disk: Mapping[str, Any]) -> str | None:
        """当前进程缓存的活动身份与磁盘 state 的差异（巡检／备份关闭式判定用）。

        比较 ``collection``／``fingerprint``／``vector_size``：只要磁盘上的 state 已不是
        本进程实际在服务的那个 generation，就不能再拿缓存状态给健康结论。
        """
        differences = [
            f"{field}: process={cached.get(field)!r} disk={disk.get(field)!r}"
            for field in ("collection", "fingerprint", "vector_size")
            if cached.get(field) != disk.get(field)
        ]
        return "; ".join(differences) if differences else None

    def snapshot_metadata(self) -> dict[str, Any]:
        """维护面只读快照：磁盘 state 现状、活动代、manifest 与磁盘文件清单。

        只读语义：不建代、不回收 generation、不改写 ``index_state.json``。**每次都重新
        读取并校验磁盘 state**，再与当前进程缓存的 ``collection``／``fingerprint``／
        ``vector_size`` 核对；磁盘损坏、缺失或“结构有效但已不是本进程活动代”都按不可信
        上报（``problem`` 说明差异），绝不拿构造时的缓存状态冒充磁盘现状。活动代缺席或
        打开失败时照常返回事实（``manifest`` 为 ``None``、``open_error`` 说明原因），让
        维护方按“缺件／损坏”判定，而不是用“能打开”冒充完整。
        """
        with self._lock:
            cached = dict(self._state) if self._state is not None else None
            raw_bytes: bytes | None = None
            try:
                if self._state_path.is_file():
                    raw_bytes = self._state_path.read_bytes()
            except OSError:
                raw_bytes = None
            if raw_bytes is not None:
                state, problem = self._state_from_bytes(raw_bytes)
                state_sha = hashlib.sha256(raw_bytes).hexdigest()
            else:
                state, problem = self._read_state()
                state_sha = None
            matches_process: bool | None = None
            if cached is not None:
                if state is None:
                    matches_process = False
                    if problem is None:
                        problem = (
                            "index state file is missing while the process holds an active state"
                        )
                else:
                    divergence = self._state_divergence(cached, state)
                    matches_process = divergence is None
                    if divergence is not None:
                        problem = (
                            "index state file on disk does not match the active "
                            f"in-memory state: {divergence}"
                        )
            names = self._generation_names()
            active = str(state["collection"]) if state and "collection" in state else None
            if active is None and cached is not None:
                active = str(cached.get("collection") or "") or None
            try:
                active_dir = self._generation_dir(active) if active else None
            except IndexStateError:
                active_dir = None
            active_present = bool(active_dir is not None and active_dir.is_dir())
            files = _tree_files(active_dir) if active_present and active_dir is not None else []

        report: dict[str, Any] = {
            "data_dir": str(self._root),
            "state": {
                "present": self._state_path.is_file(),
                "trusted": state is not None and problem is None,
                "problem": problem,
                "sha256": state_sha,
                "payload": state,
                "collection": active,
                "cached": cached,
                "matches_process": matches_process,
            },
            "generation": {
                "active": active,
                "on_disk": names,
                "active_present": active_present,
                "active_path": str(active_dir) if active_dir is not None else None,
                "files": len(files),
                "bytes": sum(size for _rel, size in files),
                "manifest_files": 0,
                "missing_files": [],
            },
            "manifest": None,
            "points": None,
            "open_error": None,
        }
        if not (state is not None and problem is None and active_present):
            return report
        try:
            with self._lock:
                generation = self._require_generation()
                manifest = _flatten_manifest(generation.shard.snapshot_manifest())
                points = int(generation.shard.info().points_count)
        except Exception as exc:  # noqa: BLE001 - 打不开／原生失败都是可审计事实
            report["open_error"] = f"{type(exc).__name__}: {exc}"
            return report
        present = {rel for rel, _size in files}
        report["manifest"] = manifest
        report["generation"]["manifest_files"] = len(manifest)
        report["generation"]["missing_files"] = sorted(
            rel for rel in manifest if rel not in present
        )
        report["points"] = points
        return report

    # ------------------------------------------------------------------ model
    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        """绑定嵌入指纹与维度。首次调用创建 generation；之后指纹／维度必须一致。"""
        name = str(fingerprint or "").strip()
        if not name:
            raise ValueError("fingerprint is required")
        if int(vector_size) <= 0:
            raise ValueError("vector_size must be positive")
        size = int(vector_size)
        with self._lock:
            state = self._state
            if state is None:
                # 状态损坏／缺失但磁盘还有 generation：不得新建空索引冒充可用
                if self._state_problem is not None:
                    raise IndexStateError(self._state_problem)
                self._create_generation(f"facts_{1:04d}", 1, name, size)
                return
            if str(state.get("fingerprint") or "") != name:
                raise IndexFingerprintMismatch(
                    "embedding fingerprint mismatch: "
                    f"index={state.get('fingerprint')} requested={name}"
                )
            if int(state.get("vector_size") or 0) != size:
                raise IndexFingerprintMismatch(
                    "vector size mismatch: "
                    f"index={state.get('vector_size')} requested={size}"
                )
            self._require_generation()

    def _create_generation(self, name: str, number: int, fingerprint: str, size: int) -> None:
        path = self._generation_dir(name)
        if path.exists():  # 崩溃残留的孤儿目录：直接重建
            shutil.rmtree(path, ignore_errors=True)
        edge = _load_edge()
        try:
            shard = edge.EdgeShard.create(str(path), self._edge_config(size))
            self._create_indexes(shard)
            shard.flush()
        except Exception as exc:  # noqa: BLE001 - 创建失败即空置
            shutil.rmtree(path, ignore_errors=True)
            raise IndexStateError(
                f"cannot create edge generation {name}: {type(exc).__name__}"
            ) from exc
        self._save_state(
            {"collection": name, "fingerprint": fingerprint, "vector_size": size, "generation": number}
        )
        previous, self._generation = self._generation, _Generation(name, shard)
        if previous is not None:
            self._retire(previous)

    # ------------------------------------------------------------------ write
    @staticmethod
    def _payload(fact: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "fact_id": str(fact.get("fact_id") or ""),
            "scope": str(fact.get("scope") or ""),
            "subject_id": fact.get("subject_id"),
            "status": str(fact.get("status") or ""),
            "valid_from": fact.get("valid_from"),
            "valid_to": fact.get("valid_to"),
            "content_sha256": str(fact.get("content_sha256") or ""),
            "embedding_fingerprint": str(fact.get("embedding_fingerprint") or ""),
            # 隐私分级随向量一起落 payload：跨域召回要在索引侧就能先收窄，
            # 不能只靠回读 SQLite 时的二次过滤。
            "visibility": str(fact.get("visibility") or "private"),
        }

    def _point(self, fact: Mapping[str, Any], vector: Sequence[float], vector_size: int) -> Any:
        fact_id = str(fact.get("fact_id") or "").strip()
        if not fact_id:
            raise ValueError("fact_id is required")
        if len(vector) != vector_size:
            raise ValueError(
                f"vector size mismatch for {fact_id}: expected {vector_size}, got {len(vector)}"
            )
        edge = _load_edge()
        try:
            return edge.Point(
                _point_id(fact_id),
                {_VECTOR_NAME: [float(value) for value in vector]},
                self._payload(fact),
            )
        except Exception as exc:  # noqa: BLE001 - payload 序列化等原生拒绝
            raise FactIndexError(
                f"qdrant_edge point rejected for {fact_id}: {type(exc).__name__}"
            ) from exc

    def _flush(self, generation: _Generation) -> None:
        """按 Edge 原生语义把 WAL 落盘；失败即关闭式上报。"""
        try:
            generation.shard.flush()
        except Exception as exc:  # noqa: BLE001 - flush 失败必须让调用方重试
            raise FactIndexError(f"qdrant_edge flush failed: {type(exc).__name__}") from exc

    def upsert(self, fact: Mapping[str, Any], vector: Sequence[float]) -> None:
        with self._lock:
            state = self._require_state()
            generation = self._require_generation()
            point = self._point(fact, vector, int(state["vector_size"]))
            edge = _load_edge()
            try:
                generation.shard.update(edge.UpdateOperation.upsert_points([point]))
            except Exception as exc:  # noqa: BLE001 - 写入失败上抛给任务重试
                raise FactIndexError(f"qdrant_edge upsert failed: {type(exc).__name__}") from exc
            self._flush(generation)

    def delete(self, fact_id: str) -> None:
        name = str(fact_id or "").strip()
        if not name:
            raise ValueError("fact_id is required")
        with self._lock:
            self._require_state()
            generation = self._require_generation()
            edge = _load_edge()
            try:
                generation.shard.update(edge.UpdateOperation.delete_points([_point_id(name)]))
            except Exception as exc:  # noqa: BLE001 - 删除失败上抛给任务重试
                raise FactIndexError(f"qdrant_edge delete failed: {type(exc).__name__}") from exc
            self._flush(generation)

    # ------------------------------------------------------------------- read
    def _search_params(self) -> Any:
        """每个向量查询都用官方 ``SearchParams(exact=True)``：禁止默认 HNSW。"""
        edge = _load_edge()
        return edge.SearchParams(exact=True, hnsw_ef=None)

    def _build_request(
        self,
        scope: str,
        vector: Sequence[float],
        limit: int,
        subject_id: str | None,
        visibility: str | None = None,
    ) -> Any:
        edge = _load_edge()
        conditions = [edge.FieldCondition(key="scope", match=edge.MatchValue(value=scope))]
        if subject_id is not None:
            conditions.append(
                edge.FieldCondition(key="subject_id", match=edge.MatchValue(value=str(subject_id)))
            )
        if visibility is not None:
            # 跨域召回：索引侧先按 visibility 收窄，绝不把 private 点送进候选池。
            conditions.append(
                edge.FieldCondition(key="visibility", match=edge.MatchValue(value=str(visibility)))
            )
        return edge.QueryRequest(
            query=edge.Query.Nearest([float(value) for value in vector], using=_VECTOR_NAME),
            limit=int(limit),
            with_payload=True,
            with_vector=False,
            filter=edge.Filter(must=conditions),
            params=self._search_params(),
        )

    def _run_search(self, generation: _Generation, request: Any) -> Sequence[Any]:
        """真实原生查询（测试可在此包一层观测／暂停，但查询本身仍是原生实现）。"""
        return generation.shard.query(request)

    def search(
        self,
        scope: str,
        vector: Sequence[float],
        *,
        limit: int = 8,
        min_score: float = 0.0,
        subject_id: str | None = None,
        visibility: str | None = None,
    ) -> list[dict[str, Any]]:
        """精确检索。返回 payload，其中 ``score`` 是 cosine 相似度。

        ``subject_id`` 与 ``visibility`` 都由调用方按需传入（设计 §6.2 的索引侧收窄）；
        索引不猜查询目标。两者在 SQLite 回读后仍要复核，索引过滤只是第一道闸。
        """
        name = str(scope or "").strip()
        if not name:
            raise IndexStateError("scope is required for recall")
        if int(limit) <= 0:
            return []
        query_vector = [float(value) for value in vector]
        with self._lock:
            state = self._require_state()
            size = int(state["vector_size"])
            if len(query_vector) != size:
                raise IndexStateError(
                    f"query vector size mismatch: expected {size}, got {len(query_vector)}"
                )
            generation = self._require_generation()
            generation.readers += 1
        try:
            request = self._build_request(name, query_vector, int(limit), subject_id, visibility)
            try:
                points = list(self._run_search(generation, request))
            except Exception as exc:  # noqa: BLE001 - 查询失败即空置
                raise IndexStateError(f"qdrant_edge query failed: {type(exc).__name__}") from exc
        finally:
            with self._lock:
                generation.readers -= 1
                if generation.retired and generation.readers <= 0:
                    self._dispose(generation)
        rows: list[dict[str, Any]] = []
        for point in points:
            score = float(point.score)
            # 索引只剔除“非正相似”的噪声；真正的相关性门在召回层。
            if score <= float(min_score):
                continue
            payload = dict(point.payload or {})
            payload["score"] = score
            rows.append(payload)
        return rows

    # ---------------------------------------------------------------- rebuild
    def rebuild(
        self,
        points: Iterable[tuple[Mapping[str, Any], Sequence[float]]],
        *,
        fingerprint: str,
        vector_size: int,
    ) -> int:
        """先在新 generation 写全量，成功后才原子切换；任何失败保留旧索引。"""
        name = str(fingerprint or "").strip()
        if not name:
            raise ValueError("fingerprint is required")
        if int(vector_size) <= 0:
            raise ValueError("vector_size must be positive")
        size = int(vector_size)
        with self._rebuild_lock:
            # 只在快照和切换时短暂持状态锁；写影子 generation 的整段时间不阻塞只读查询，
            # 旧索引继续服务（设计 §7）。
            with self._lock:
                previous = dict(self._state) if self._state else None
                # 旧 generation 缺席（首次建库、旧内核遗留 state、索引丢失）不阻断重建：
                # 重建本来就会产出新的一代，这里只是尽量让旧索引继续服务到切换那一刻。
                try:
                    self._require_generation()
                except IndexStateError:
                    pass
                number = self._next_generation_number(previous)
            shadow_name = f"{_GENERATION_PREFIX}{number:04d}"
            shadow = self._create_shadow(shadow_name, size)
            written = 0
            try:
                batch: list[Any] = []
                for fact, vector in points:
                    batch.append(self._point(fact, vector, size))
                    if len(batch) >= _UPSERT_BATCH:
                        self._shadow_update(shadow, batch)
                        written += len(batch)
                        batch = []
                if batch:
                    self._shadow_update(shadow, batch)
                    written += len(batch)
                self._flush(shadow)
                self._shadow_optimize(shadow)
            except BaseException:
                self._drop_generation(shadow)
                raise
            with self._lock:
                self._save_state(
                    {
                        "collection": shadow_name,
                        "fingerprint": name,
                        "vector_size": size,
                        "generation": number,
                    }
                )
                previous_generation = self._generation
                self._generation = shadow
                if previous_generation is not None and previous_generation is not shadow:
                    self._retire(previous_generation)
            return written

    def _create_shadow(self, name: str, size: int) -> _Generation:
        path = self._generation_dir(name)
        if path.exists():  # 上一次崩溃残留：影子目录不承载任何读者
            shutil.rmtree(path, ignore_errors=True)
        edge = _load_edge()
        try:
            shard = edge.EdgeShard.create(str(path), self._edge_config(size))
            self._create_indexes(shard)
        except Exception as exc:  # noqa: BLE001 - 影子建不起来就不切换
            shutil.rmtree(path, ignore_errors=True)
            raise FactIndexError(f"cannot create edge generation {name}: {type(exc).__name__}") from exc
        return _Generation(name, shard)

    @staticmethod
    def _shadow_update(generation: _Generation, batch: Sequence[Any]) -> None:
        edge = _load_edge()
        try:
            generation.shard.update(edge.UpdateOperation.upsert_points(list(batch)))
        except Exception as exc:  # noqa: BLE001 - 影子写失败即放弃本次重建
            raise FactIndexError(
                f"qdrant_edge rebuild failed: {type(exc).__name__}"
            ) from exc

    @staticmethod
    def _shadow_optimize(generation: _Generation) -> None:
        try:
            generation.shard.optimize()
        except Exception as exc:  # noqa: BLE001 - 影子优化失败统一封装为 FactIndexError 中止重建
            raise FactIndexError(f"qdrant_edge optimize failed: {type(exc).__name__}") from exc

    def _drop_generation(self, generation: _Generation) -> None:
        try:
            generation.shard.close()
        except Exception:  # noqa: BLE001 - 清理失败不影响上抛
            pass
        try:
            shutil.rmtree(self._generation_dir(generation.name), ignore_errors=True)
        except IndexStateError:
            pass
