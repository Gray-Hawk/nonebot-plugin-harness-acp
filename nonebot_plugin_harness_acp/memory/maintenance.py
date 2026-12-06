"""派生索引维护闭环：完整性巡检、备份与从 SQLite 权威库全量重建。

派生索引（Qdrant Edge）只是一层可重建数据：**SQLite 是权威事实库**。因此本模块只做
三件事，并且每件都返回可审计的真实执行结果：

* :func:`inspect_index` —— 结构事实（state／活动代／manifest 缺件／点数）＋ 用 SQLite
  侧文本重新嵌入得到的**已知探针**做 exact 回查；区分 healthy／degraded／corrupt／error，
  绝不以“引擎还能打开”代表完整。只读：不删最后一代、不写 state、不自举空索引。
* :func:`backup` —— 在与写入相同的 flush 边界上，先用**只读源连接 + online backup**
  备份 SQLite 并做 ``quick_check``，再把活动代整目录复制到**全新路径**（永不覆盖），
  记录 state／活动代／文件清单与逐文件 sha256，最后用生产同款 ``FactIndex`` 重新打开
  副本做实测。失败只清理半截备份，绝不动在线索引。
* :func:`rebuild_from_store` —— 只从 SQLite 合格事实与现有嵌入管线产生向量，复用
  ``FactIndex.rebuild`` 的 generation 影子切换；切换前后核对合格事实数、实际写入数、
  探针召回与来源完整性，重复执行幂等。失败保留旧代，不悄悄空库。

所有嵌入调用都在调用线程里通过 ``asyncio.run`` 执行；若本模块被事件循环线程直接调用，
会显式失败而不是把阻塞推理塞回 NB 循环（服务侧通过写队列工作线程进入）。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .index import FactIndex

try:  # 维护模块本身不依赖 NoneBot
    from nonebot import logger
except Exception:  # noqa: BLE001 - 无 NoneBot 时退化为标准日志
    logger = logging.getLogger("memory.maintenance")

__all__ = [
    "CORRUPT",
    "DEGRADED",
    "ERROR",
    "HEALTHY",
    "MaintenanceError",
    "backup",
    "backup_database",
    "eligible_facts",
    "eligible_snapshot",
    "inspect_index",
    "probe_facts",
    "probe_hits",
    "rebuild_from_store",
]

HEALTHY = "healthy"
DEGRADED = "degraded"
CORRUPT = "corrupt"
ERROR = "error"

_PROBE_DEPTH = 5
_CHUNK = 1024 * 1024


class MaintenanceError(RuntimeError):
    """维护动作无法给出可验证的成功结果；``report`` 带当次可审计事实。"""

    def __init__(self, message: str, *, report: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, Any] = dict(report or {})


# --------------------------------------------------------------------------- #
# 权威侧：合格事实与已知探针
# --------------------------------------------------------------------------- #
def eligible_facts(store: Any, *, limit: int = 5000) -> list[Any]:
    """重建／巡检口径的合格事实：``active`` 且未被替代。

    与 ``MemoryService._reindex_sync`` 同一口径（scope 无关、全量）；来源完整性由
    :func:`rebuild_from_store` 在写入前单独核对，不在这里静默丢弃。
    ``MemoryStore.indexable_facts`` 把谓词放进 SQL，避免 superseded 行白占 ``LIMIT``。
    """
    return [
        fact
        for fact in store.indexable_facts(limit=limit)
        if not fact.superseded_by
    ]


def eligible_snapshot(store: Any, *, limit: int = 5000) -> tuple[list[Any], bool]:
    """返回 ``(合格事实, 是否被上限截断)``。

    ``MemoryStore.iter_facts`` 是 ``LIMIT`` 查询；命中上限时不能把“拿到的这一批”当作
    全量（否则重建会悄悄写一个残缺索引）。截断必须显式上报，由调用方 fail-closed。
    """
    facts = eligible_facts(store, limit=limit)
    return facts, len(facts) >= int(limit)


def probe_facts(store: Any, *, limit: int = 8) -> list[dict[str, Any]]:
    """确定性抽取若干合格事实作为已知探针（不落正文进报告）。"""
    facts = eligible_facts(store)
    if not facts or int(limit) <= 0:
        return []
    count = int(limit)
    if len(facts) <= count:
        chosen = facts
    else:
        stride = max(1, len(facts) // count)
        chosen = facts[::stride][:count]
    return [
        {
            "fact_id": fact.fact_id,
            "scope": fact.scope,
            "subject_id": fact.subject_id,
            "text": fact.text,
        }
        for fact in chosen
    ]


def probe_hits(
    index: Any,
    probes: Sequence[Mapping[str, Any]] | None,
    embedding: Any = None,
    *,
    vectors: Sequence[Sequence[float]] | None = None,
    depth: int = _PROBE_DEPTH,
) -> dict[str, Any]:
    """用**权威侧**文本向量回查索引：命中即证明向量区仍能按原文召回。"""
    items = [dict(item) for item in (probes or ())]
    if not items:
        return {"checked": 0, "hits": 0, "misses": [], "errors": []}
    if vectors is None:
        if embedding is None:
            raise MaintenanceError("probes need an embedding pipeline or precomputed vectors")
        vectors = _embed(embedding, [str(item.get("text") or "") for item in items])
    vectors = list(vectors)
    if len(vectors) != len(items):
        raise MaintenanceError(
            f"probe vector count mismatch: {len(vectors)} vectors for {len(items)} probes"
        )
    hits = 0
    misses: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for item, vector in zip(items, vectors):
        fact_id = str(item.get("fact_id") or "")
        try:
            rows = index.search(
                str(item.get("scope") or ""),
                vector,
                limit=max(1, int(depth)),
                subject_id=item.get("subject_id"),
            )
        except Exception as exc:  # noqa: BLE001 - 原生错误必须作为事实上报
            errors.append({"fact_id": fact_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        ids = [str(row.get("fact_id") or "") for row in rows]
        if fact_id and fact_id in ids:
            hits += 1
        else:
            misses.append({"fact_id": fact_id, "top": ids[:3]})
    return {"checked": len(items), "hits": hits, "misses": misses, "errors": errors}


# --------------------------------------------------------------------------- #
# 巡检
# --------------------------------------------------------------------------- #
def inspect_index(
    index: Any,
    *,
    probes: Sequence[Mapping[str, Any]] | None = None,
    probe_vectors: Sequence[Sequence[float]] | None = None,
    embedding: Any = None,
    expected_fingerprint: str | None = None,
    expected_vector_size: int | None = None,
    eligible_facts: int | None = None,
) -> dict[str, Any]:
    """巡检一个 ``FactIndex`` 数据目录，返回可审计事实与四态结论。

    ``probes`` 是权威侧（SQLite 文本）已知探针；探针数量与采样由调用方决定
    （服务／脚本都用 :func:`probe_facts`）。
    """
    try:
        meta = index.snapshot_metadata()
    except Exception as exc:  # noqa: BLE001 - 巡检自身失败也不能假装 healthy
        return _inspection_error(f"snapshot_metadata failed: {type(exc).__name__}: {exc}")

    state = dict(meta.get("state") or {})
    generation = dict(meta.get("generation") or {})
    payload = dict(state.get("payload") or {})
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    check("state_present", bool(state.get("present")))
    check("state_trusted", bool(state.get("trusted")), state.get("problem") or "")
    if state.get("matches_process") is not None:
        check(
            "state_matches_process",
            bool(state.get("matches_process")),
            state.get("problem") or "",
        )
    check(
        "active_generation_present",
        bool(generation.get("active_present")),
        str(generation.get("active") or ""),
    )
    missing = [str(item) for item in (generation.get("missing_files") or [])]
    check("manifest_files_present", not missing, ", ".join(missing[:8]))
    open_error = str(meta.get("open_error") or "")
    check("native_open", not open_error, open_error)
    points = meta.get("points")
    check("points_readable", points is not None, "" if points is not None else "points unavailable")

    actual_fingerprint = payload.get("fingerprint")
    fingerprint = {
        "expected": expected_fingerprint,
        "actual": None if actual_fingerprint is None else str(actual_fingerprint),
        "match": None,
    }
    if expected_fingerprint is not None:
        match = bool(state.get("trusted")) and str(actual_fingerprint or "") == str(expected_fingerprint)
        fingerprint["match"] = match
        check(
            "fingerprint_matches",
            match,
            f"index={actual_fingerprint} expected={expected_fingerprint}",
        )

    actual_size = payload.get("vector_size")
    size_info = {
        "expected": expected_vector_size,
        "actual": None if actual_size is None else int(actual_size),
        "match": None,
    }
    if expected_vector_size is not None:
        match = bool(state.get("trusted")) and int(actual_size or 0) == int(expected_vector_size)
        size_info["match"] = match
        check("vector_size_matches", match, f"index={actual_size} expected={expected_vector_size}")

    coverage = {
        "eligible_facts": eligible_facts,
        "points": points,
        "missing": None,
        "stale": None,
    }
    coverage_gap = 0
    if eligible_facts is not None and points is not None:
        coverage_gap = max(0, int(eligible_facts) - int(points))
        stale = max(0, int(points) - int(eligible_facts))
        coverage["missing"] = coverage_gap
        coverage["stale"] = stale
        check(
            "coverage_reconciles",
            coverage_gap == 0 and stale == 0,
            f"eligible={eligible_facts} points={points}",
        )
    else:
        check("coverage_reconciles", True, "not_checked")

    probe_report: dict[str, Any] = {
        "checked": 0,
        "hits": 0,
        "misses": [],
        "errors": [],
        "source": "",
    }
    if probes:
        try:
            probe_report = dict(
                probe_hits(index, probes, embedding, vectors=probe_vectors)
            )
            probe_report["source"] = "reused_vectors" if probe_vectors is not None else "embedding"
            probe_ok = (
                not probe_report["misses"]
                and not probe_report["errors"]
                and probe_report["hits"] == probe_report["checked"]
            )
            check(
                "self_query",
                probe_ok,
                f"hits={probe_report['hits']}/{probe_report['checked']}",
            )
        except Exception as exc:  # noqa: BLE001 - 探针跑不起来也是巡检事实
            probe_report = {
                "checked": len(list(probes)),
                "hits": 0,
                "misses": [],
                "errors": [{"fact_id": "-", "error": f"{type(exc).__name__}: {exc}"}],
                "source": "failed",
            }
            check("self_query", False, f"{type(exc).__name__}: {exc}")
    else:
        check("self_query", True, "not_requested")

    report: dict[str, Any] = {
        "op": "inspect",
        "status": HEALTHY,
        "ok": True,
        "usable": True,
        "reason": "",
        "data_dir": str(meta.get("data_dir") or ""),
        "state": state,
        "generation": generation,
        "manifest": meta.get("manifest"),
        "points": points,
        "fingerprint": fingerprint,
        "vector_size": size_info,
        "coverage": coverage,
        "vectors": probe_report,
        "checks": checks,
    }
    if "qdrant-edge-py is not installed" in open_error:
        return {**report, "status": ERROR, "ok": False, "reason": f"dependency:{open_error}"}

    corrupt: list[str] = []
    degraded: list[str] = []
    if not state.get("present") and not generation.get("on_disk"):
        degraded.append("not_initialised")
    if state.get("present") and not state.get("trusted"):
        corrupt.append(f"state_untrusted:{state.get('problem') or 'state is not trustworthy'}")
    elif not state.get("present") and generation.get("on_disk"):
        corrupt.append("state_untrusted:index_state.json missing but generation(s) exist")
    if state.get("trusted") and not generation.get("active_present"):
        corrupt.append(f"active_generation_missing:{generation.get('active')}")
    if missing:
        corrupt.append(f"manifest_files:{','.join(missing[:4])}")
    if open_error:
        corrupt.append(f"native_open:{open_error}")
    if fingerprint["match"] is False:
        corrupt.append(
            f"fingerprint_mismatch:index={fingerprint['actual']} expected={fingerprint['expected']}"
        )
    if size_info["match"] is False:
        corrupt.append(
            f"vector_size_mismatch:index={size_info['actual']} expected={size_info['expected']}"
        )
    if probes and (probe_report["misses"] or probe_report["errors"]):
        detail = f"hits={probe_report['hits']}/{probe_report['checked']}"
        if probe_report["errors"]:
            detail += f" errors={probe_report['errors'][0].get('error', '')}"
        if coverage_gap:
            # 索引本身落后于权威库：召回缺失是覆盖问题，不做“向量区损坏”归因。
            degraded.append(f"coverage:{detail}")
        else:
            corrupt.append(f"self_query:{detail}")
    if coverage["missing"] is not None and (coverage["missing"] or coverage["stale"]):
        degraded.append(
            "coverage:eligible={} points={} missing={} stale={}".format(
                coverage["eligible_facts"], coverage["points"], coverage["missing"], coverage["stale"]
            )
        )

    if corrupt:
        report.update(status=CORRUPT, ok=False, usable=False, reason=corrupt[0])
    elif degraded:
        report.update(status=DEGRADED, ok=False, usable=True, reason=degraded[0])
    return report


def _inspection_error(detail: str) -> dict[str, Any]:
    return {
        "op": "inspect",
        "status": ERROR,
        "ok": False,
        "usable": False,
        "reason": f"inspection_failed:{detail}",
        "checks": [{"name": "inspection", "ok": False, "detail": detail}],
        "state": {},
        "generation": {},
        "manifest": None,
        "points": None,
        "fingerprint": {"expected": None, "actual": None, "match": None},
        "vector_size": {"expected": None, "actual": None, "match": None},
        "coverage": {"eligible_facts": None, "points": None, "missing": None, "stale": None},
        "vectors": {"checked": 0, "hits": 0, "misses": [], "errors": [], "source": ""},
    }


# --------------------------------------------------------------------------- #
# 备份
# --------------------------------------------------------------------------- #
def backup_database(source: Path | str, target: Path | str) -> dict[str, Any]:
    """只读源连接 + SQLite online backup，并在**目标副本**上做 ``quick_check``。"""
    source_path = Path(source)
    target_path = Path(target)
    if not source_path.is_file():
        raise MaintenanceError(f"authoritative database is missing: {source_path}")
    if target_path.exists():
        raise MaintenanceError(f"backup target already exists (never overwrite): {target_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    source_bytes = source_path.stat().st_size
    conn = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=1")
        dest = sqlite3.connect(str(target_path))
        try:
            conn.backup(dest)
            dest.commit()
            row = dest.execute("PRAGMA quick_check").fetchone()
            check = str(row[0]) if row else "missing"
            pages = int(dest.execute("PRAGMA page_count").fetchone()[0])
        finally:
            dest.close()
    finally:
        conn.close()
    digest = _file_sha256(target_path)
    report = {
        "source": str(source_path),
        "target": str(target_path),
        "source_readonly": True,
        "source_bytes": source_bytes,
        "quick_check": check,
        "pages": pages,
        "bytes": target_path.stat().st_size,
        "sha256": digest,
    }
    if check.lower() != "ok":
        raise MaintenanceError(f"sqlite backup quick_check failed: {check}", report=report)
    return report


def backup(
    store: Any,
    index: Any,
    backup_root: Path | str,
    *,
    label: str = "",
    probes: Sequence[Mapping[str, Any]] | None = None,
    probe_vectors: Sequence[Sequence[float]] | None = None,
    embedding: Any = None,
    expected_fingerprint: str | None = None,
    expected_vector_size: int | None = None,
    now: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """SQLite + Edge 一起备份到全新路径；成功以“副本重新打开实测”为准。"""
    root_path = Path(backup_root)
    if dry_run:
        meta = index.snapshot_metadata()
        state = dict(meta.get("state") or {})
        # dry-run 也是“能不能备份”的结论：磁盘 state 损坏／缺失／已不是本进程活动代时
        # 必须和真实备份同一条关闭式判定，不能返回一个虚假的 planned。
        if not state.get("trusted") or not (meta.get("generation") or {}).get("active_present"):
            raise MaintenanceError(
                "index is not in a trustworthy state for backup: "
                f"{state.get('problem') or 'active generation missing'}",
            )
        return {
            "op": "backup",
            "status": "planned",
            "ok": True,
            "dry_run": True,
            "root": str(_predict_target(root_path, label, now)),
            "database": {"source": str(getattr(store, "path", "")), "target": None},
            "index": {
                "source": str(meta.get("generation", {}).get("active_path") or ""),
                "target": None,
                "generation": meta.get("generation", {}).get("active"),
                "points": meta.get("points"),
                "files": meta.get("generation", {}).get("files"),
                "manifest_files": meta.get("generation", {}).get("manifest_files"),
            },
        }

    root = _unique_target(root_path, label, now)
    report: dict[str, Any] = {
        "op": "backup",
        "status": "failed",
        "ok": False,
        "dry_run": False,
        "root": str(root),
        "database": None,
        "index": None,
        "errors": [],
    }
    try:
        # 1) 先确认状态可信，再 flush：状态不可信时给出可审计的拒绝，而不是让原生
        #    flush 的异常冒成另一种错误类型。
        meta = index.snapshot_metadata()
        state = dict(meta.get("state") or {})
        if not state.get("trusted") or not meta.get("generation", {}).get("active_present"):
            raise MaintenanceError(
                "index is not in a trustworthy state for backup: "
                f"{state.get('problem') or 'active generation missing'}",
                report=report,
            )
        # 2) 与写入同一个 flush 边界：把 WAL 落盘后重新取一次活动代事实。
        index.flush()
        meta = index.snapshot_metadata()
        state = dict(meta.get("state") or {})
        if not state.get("trusted") or not meta.get("generation", {}).get("active_present"):
            raise MaintenanceError(
                "index stopped being trustworthy at the flush boundary: "
                f"{state.get('problem') or 'active generation missing'}",
                report=report,
            )
        vectors: Sequence[Sequence[float]] | None = probe_vectors
        live_probe: dict[str, Any] | None = None
        if probes:
            if vectors is None:
                if embedding is None:
                    raise MaintenanceError("backup probes need an embedding pipeline")
                vectors = _embed(embedding, [str(item.get("text") or "") for item in probes])
            live_probe = probe_hits(index, probes, vectors=vectors)

        report["database"] = backup_database(Path(store.path), root / "facts.db")
        report["index"] = _backup_index(
            meta,
            root / "index",
            probes=probes,
            probe_vectors=vectors,
            embedding=embedding,
            live_probe=live_probe,
            expected_fingerprint=expected_fingerprint,
            expected_vector_size=expected_vector_size,
        )
        report.update(status="ok", ok=True)
        (root / "manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "memory: backup done root={} facts_bytes={} index_files={}",
            root,
            report["database"]["bytes"],
            report["index"]["files"],
        )
        return report
    except MaintenanceError:
        shutil.rmtree(root, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001 - 维护失败统一成可审计错误
        shutil.rmtree(root, ignore_errors=True)
        report["errors"] = [f"{type(exc).__name__}: {exc}"]
        raise MaintenanceError(
            f"backup failed: {type(exc).__name__}: {exc}", report=report
        ) from exc
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


def _backup_index(
    meta: Mapping[str, Any],
    target_root: Path,
    *,
    probes: Sequence[Mapping[str, Any]] | None,
    probe_vectors: Sequence[Sequence[float]] | None,
    embedding: Any,
    live_probe: Mapping[str, Any] | None,
    expected_fingerprint: str | None,
    expected_vector_size: int | None,
) -> dict[str, Any]:
    generation = meta.get("generation") or {}
    name = str(generation.get("active") or "")
    source = Path(str(generation.get("active_path") or ""))
    if not name or not source.is_dir():
        raise MaintenanceError(f"active generation directory is missing: {source}")
    target_root.mkdir(parents=True, exist_ok=True)
    target = target_root / name
    copied = _copy_tree_hashes(source, target)
    state_path = Path(str(meta.get("data_dir") or "")) / "index_state.json"
    state_payload = state_path.read_bytes()
    (target_root / "index_state.json").write_bytes(state_payload)

    # 用生产同款 FactIndex 重新打开备份副本：能打开还不够，必须实测召回。
    copy_index = FactIndex(target_root)
    try:
        inspection = inspect_index(
            copy_index,
            probes=probes,
            probe_vectors=probe_vectors,
            embedding=embedding,
            expected_fingerprint=expected_fingerprint,
            expected_vector_size=expected_vector_size,
            eligible_facts=meta.get("points"),
        )
    finally:
        copy_index.close()

    # 原生 load 会重写 edge_config／journal（引擎正常行为），因此报告记录的是**验证后**
    # 的最终副本哈希，并单列验证过程改变了哪些文件。
    hashes = _tree_hashes(target)
    changed = sorted(rel for rel in copied if copied[rel] != hashes.get(rel))
    copied_points = inspection.get("coverage", {}).get("points")
    verified = bool(
        inspection.get("status") in {HEALTHY, DEGRADED}
        and copied_points == meta.get("points")
        and not inspection.get("vectors", {}).get("errors")
        and (
            live_probe is None
            or inspection.get("vectors", {}).get("hits") == live_probe.get("hits")
        )
    )
    report = {
        "source": str(source),
        "target": str(target_root),
        "generation": name,
        "state_sha256": hashlib.sha256(state_payload).hexdigest(),
        "files": len(hashes),
        "bytes": sum(size for _rel, size in _tree_sizes(target)),
        "manifest_files": generation.get("manifest_files"),
        "points": meta.get("points"),
        "backup_points": copied_points,
        "inspection_status": inspection.get("status"),
        "inspection_reason": inspection.get("reason"),
        "verified": verified,
        "hashes": hashes,
        "hash_changes_after_verify": changed,
        "probe": {
            "live": None if live_probe is None else {
                "checked": live_probe.get("checked"),
                "hits": live_probe.get("hits"),
            },
            "backup": {
                "checked": inspection.get("vectors", {}).get("checked"),
                "hits": inspection.get("vectors", {}).get("hits"),
            },
        },
    }
    if not verified:
        raise MaintenanceError(
            "backup verification failed: "
            f"status={inspection.get('status')} reason={inspection.get('reason')}",
            report=report,
        )
    return report


def _predict_target(root: Path, label: str, now: float | None) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now if now is not None else time.time()))
    slug = _slug(label)
    prefix = f"{slug}-" if slug else ""
    candidate = root / f"{prefix}{stamp}"
    counter = 2
    while candidate.exists():
        candidate = root / f"{prefix}{stamp}-{counter}"
        counter += 1
    return candidate


def _unique_target(root: Path, label: str, now: float | None) -> Path:
    """分配全新备份目录：并发/重名时递增后缀，绝不覆盖已有备份。"""
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(1000):
        candidate = _predict_target(root, label, now)
        try:
            candidate.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise MaintenanceError(f"cannot allocate a fresh backup path under {root}")


def _slug(label: str) -> str:
    raw = str(label or "").strip().lower()
    return "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in raw)[:32].strip("-")


# --------------------------------------------------------------------------- #
# 全量重建
# --------------------------------------------------------------------------- #
def rebuild_from_store(
    store: Any,
    index: Any,
    embedding: Any,
    *,
    fingerprint: str,
    vector_size: int,
    batch_size: int = 64,
    probe_limit: int = 8,
    dry_run: bool = False,
    eligible_limit: int = 5000,
) -> dict[str, Any]:
    """只从 SQLite 权威事实与现有嵌入管线全量重建；影子切换后逐项核对。"""
    name = str(fingerprint or "").strip()
    if not name:
        raise MaintenanceError("fingerprint is required for rebuild")
    if int(vector_size) <= 0:
        raise MaintenanceError("vector_size must be positive")
    size = int(vector_size)
    started = time.perf_counter()
    previous = _active_collection(index)
    try:
        before_meta = index.snapshot_metadata()
        previous_dirs = list(before_meta.get("generation", {}).get("on_disk") or [])
    except Exception:  # noqa: BLE001 - 快照失败不影响重建本身
        previous_dirs = []
    facts, capped = eligible_snapshot(store, limit=eligible_limit)
    fact_ids = [fact.fact_id for fact in facts]
    records = store.recall_records(fact_ids)
    missing_records = [fact_id for fact_id in fact_ids if fact_id not in records]
    broken_sources: list[str] = []
    for fact in facts:
        record = records.get(fact.fact_id) or {}
        sources = record.get("sources") or []
        if not sources or any(str(item.get("scope") or "") != fact.scope for item in sources):
            broken_sources.append(fact.fact_id)

    report: dict[str, Any] = {
        "op": "rebuild",
        "status": "planned" if dry_run else "pending",
        "ok": True,
        "dry_run": bool(dry_run),
        "previous_version": previous,
        "previous_on_disk": previous_dirs,
        "active_version": previous,
        "eligible_facts": len(facts),
        "eligible_capped": capped,
        "records": len(records),
        "missing_records": missing_records,
        "broken_sources": broken_sources,
        "would_write": len(facts),
        "written": 0,
        "points_after": None,
        "probe": {"checked": 0, "hits": 0, "misses": [], "errors": []},
        "sources": {"checked": 0, "complete": 0, "mismatched": []},
        "duration_ms": 0,
        "reason": "",
    }
    if capped:
        report.update(
            status="refused",
            ok=False,
            reason="eligible_limit",
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        logger.warning(
            "memory: rebuild refused eligible_limit={} (refusing to write a partial index)",
            eligible_limit,
        )
        return report
    if missing_records or broken_sources:
        report.update(
            status="refused",
            ok=False,
            reason="missing_record" if missing_records else "source_integrity",
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        logger.warning(
            "memory: rebuild refused missing_records={} broken_sources={}",
            len(missing_records),
            len(broken_sources),
        )
        return report
    if dry_run:
        report["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return report

    vectors: list[list[float]] = []
    step = max(1, int(batch_size))
    for start in range(0, len(facts), step):
        chunk = [fact.text for fact in facts[start : start + step]]
        vectors.extend(_embed(embedding, chunk))
    if len(vectors) != len(facts):
        raise MaintenanceError(
            f"embedding count mismatch during rebuild: {len(vectors)} != {len(facts)}",
            report=report,
        )
    points = [(records[fact.fact_id], vector) for fact, vector in zip(facts, vectors)]

    try:
        written = index.rebuild(points, fingerprint=name, vector_size=size)
    except BaseException as exc:  # noqa: BLE001 - 失败保留旧代，原样上抛
        report.update(status="failed", ok=False, reason=f"{type(exc).__name__}: {exc}")
        raise
    active = _active_collection(index)
    meta = index.snapshot_metadata()
    points_after = meta.get("points")

    indices = _sample_indices(len(facts), probe_limit)
    probes = [
        {
            "fact_id": facts[position].fact_id,
            "scope": facts[position].scope,
            "subject_id": facts[position].subject_id,
        }
        for position in indices
    ]
    probe_report = probe_hits(
        index, probes, vectors=[vectors[position] for position in indices]
    )
    source_checked = 0
    mismatched: list[str] = []
    for position in indices:
        fact = facts[position]
        sources = store.sources_for(fact.fact_id)
        source_checked += 1
        if not sources or any(source.scope != fact.scope for source in sources):
            mismatched.append(fact.fact_id)
    sources_report = {
        "checked": source_checked,
        "complete": source_checked - len(mismatched),
        "mismatched": mismatched,
    }

    ok = bool(
        written == len(facts)
        and points_after == written
        and not probe_report["misses"]
        and not probe_report["errors"]
        and not mismatched
    )
    report.update(
        status="switched" if ok else "verification_failed",
        ok=ok,
        active_version=active,
        written=written,
        points_after=points_after,
        probe=probe_report,
        sources=sources_report,
        duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        reason="" if ok else "post_rebuild_verification",
    )
    if not ok:
        raise MaintenanceError(
            "rebuild finished but verification failed: "
            f"written={written} points={points_after} "
            f"probe_hits={probe_report['hits']}/{probe_report['checked']} "
            f"source_mismatch={len(mismatched)}",
            report=report,
        )
    logger.info(
        "memory: rebuild done facts={} collection={} probes={}/{}",
        written,
        active,
        probe_report["hits"],
        probe_report["checked"],
    )
    return report


def _active_collection(index: Any) -> str:
    try:
        return str(index.active_collection)
    except Exception:  # noqa: BLE001 - 首次重建/状态不可信时没有活动集合
        return ""


def _sample_indices(total: int, limit: int) -> list[int]:
    if total <= 0 or int(limit) <= 0:
        return []
    count = min(int(limit), total)
    if count == total:
        return list(range(total))
    stride = max(1, total // count)
    picks = list(range(0, total, stride))[:count]
    if picks[-1] != total - 1:
        picks[-1] = total - 1
    return picks


# --------------------------------------------------------------------------- #
# 嵌入与文件工具
# --------------------------------------------------------------------------- #
def _embed(embedding: Any, texts: Sequence[str]) -> list[list[float]]:
    """在工作线程里跑一次嵌入；事件循环线程调用时显式失败（不当成同步 API）。"""
    payload = [str(text) for text in texts]
    if not payload:
        return []
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return list(asyncio.run(embedding.embed(payload)))
    raise MaintenanceError(
        "maintenance embedding must run off the event loop (use the service write queue)"
    )


def _copy_tree_hashes(source: Path, target: Path) -> dict[str, str]:
    """逐文件复制并记录 sha256；``xb`` 打开目标文件，绝不覆盖已有文件。"""
    target.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        destination = target / rel
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with path.open("rb") as reader, destination.open("xb") as writer:
            for chunk in iter(lambda: reader.read(_CHUNK), b""):
                digest.update(chunk)
                writer.write(chunk)
        hashes[str(rel)] = digest.hexdigest()
    return hashes


def _tree_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(root))] = _file_sha256(path)
    return hashes


def _tree_sizes(root: Path) -> list[tuple[str, int]]:
    sizes: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            sizes.append((str(path.relative_to(root)), path.stat().st_size))
    return sizes


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()
