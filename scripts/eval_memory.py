#!/usr/bin/env python3
"""长期记忆评测入口：校验数据集、多种策略同场、落盘 JSON＋Markdown。

用法（在插件工作树根目录执行）：:

    # 仓库内合成集（默认：只接受 synthetic=true，四种伪检索同场）
    python scripts/eval_memory.py

    # 外部数据集（可指向仓库外的私有目录）
    python scripts/eval_memory.py --dataset-dir /path/to/dataset --out-dir /path/to/out

    # 生产材料（真实聊天记录）＋真实 SQLite FTS5 基线
    python scripts/eval_memory.py --profile production --strategies fake+fts5 \
        --dataset-dir /path/to/private/dataset --out-dir /path/to/private/reports

``--profile production`` 会强制 :func:`validate_dataset` 的生产画像校验
（provenance／evidence／probe_check／人工复核必须 pending）。``--strategies fake+fts5``
里的 ``fts5`` 是**真实** SQLite FTS5（trigram＋bm25）索引，``fake`` 仍是伪检索管线；
报告中逐行标注 backend，真实嵌入未接入时不会给出"最终排名"。

本脚本不部署、不重启、不写生产库；报告只会写到 ``--out-dir``。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时的导入路径
    sys.path.insert(0, str(ROOT))

from scripts.memory_evaluation import (  # noqa: E402 - 需要在 sys.path 调整之后导入
    EvalPolicy,
    FtsStrategy,
    HybridStrategy,
    MemoryStackStrategy,
    NoMemoryStrategy,
    SqliteFtsStrategy,
    VectorStrategy,
    build_report,
    evaluate_dataset_with_fake_backends,
    evaluate_dataset_with_strategies,
    load_corpus,
    load_questions,
    load_review_round,
    render_markdown_report,
    sweep_vector_floor,
    validate_dataset,
)

DEFAULT_DATASET_DIR = ROOT / "tests" / "fixtures" / "synthetic_memory_eval"
DEFAULT_OUT_DIR = Path("./memory-eval-output")
CST = timezone(timedelta(hours=8))

FAKE_PIPELINE_NOTICE = (
    "内置策略为字符 n-gram／哈希向量伪检索，仅验证评测管线，不代表真实模型排名；"
    "真实索引与嵌入就绪后必须用 RetrievalStrategy 注入重跑。"
)
MIXED_NOTICE = (
    "混合后端：fts5 行是真实 SQLite FTS5(trigram+bm25) 词法基线；"
    "fts／vector／hybrid 行仍是字符 n-gram／哈希向量伪检索，只验证管线。"
    "真实嵌入未接入，禁止把本报告当最终排名。"
)
FTS5_ONLY_NOTICE = (
    "真实 SQLite FTS5(trigram+bm25) 词法基线；未接入真实嵌入，不含向量与混合排名结论。"
)
REAL_NOTICE = (
    "真实记忆栈：memory/store.py SQLite FTS5 ＋ memory/index.py 嵌入式 Qdrant ＋ "
    "EmbeddingWorker 真实模型推理；同一份 cutoff／scope／空置门与线上 RecallPolicy 对齐。"
    "本报告是检索层指标，不是端到端回答质量；题目人工复核未完成前不得当上线依据。"
)


def _now() -> str:
    return datetime.now(tz=CST).isoformat(timespec="seconds")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_comparison(
    corpus: dict,
    questions: dict,
    policy: EvalPolicy,
    strategy_set: str,
    *,
    fts5_source: str,
    real_model: str = "BAAI/bge-small-zh-v1.5",
    real_model_dim: int = 512,
    real_model_cache: str | None = None,
    real_data_dir: str | None = None,
    real_keep_data: bool = False,
    subject_control: bool = False,
) -> dict:
    """按 --strategies 组装策略集合；默认与历史行为一致（四种伪检索）。"""
    if strategy_set == "fake":
        if corpus.get("synthetic") is False:
            # 生产语料也允许只看伪检索管线，但必须显式标注不是真实排名。
            return evaluate_dataset_with_strategies(
                [NoMemoryStrategy(), FtsStrategy(), VectorStrategy(), HybridStrategy()],
                corpus,
                questions,
                policy=policy,
                backend="fake",
                backend_notice=FAKE_PIPELINE_NOTICE,
            )
        return evaluate_dataset_with_fake_backends(corpus, questions, policy=policy)

    fts5 = SqliteFtsStrategy(source=fts5_source)
    if strategy_set == "fts5":
        return evaluate_dataset_with_strategies(
            [NoMemoryStrategy(), fts5],
            corpus,
            questions,
            policy=policy,
            backend="real-sqlite-fts5",
            backend_notice=FTS5_ONLY_NOTICE,
        )
    if strategy_set == "fake+fts5":
        return evaluate_dataset_with_strategies(
            [
                NoMemoryStrategy(),
                FtsStrategy(),
                VectorStrategy(),
                HybridStrategy(),
                fts5,
            ],
            corpus,
            questions,
            policy=policy,
            backend="mixed",
            backend_notice=MIXED_NOTICE,
        )
    if strategy_set in ("real", "real+fts5"):
        strategies: list = [NoMemoryStrategy()]
        strategies.extend(
            MemoryStackStrategy(
                mode,
                model_name=real_model,
                model_dim=real_model_dim,
                cache_dir=real_model_cache,
                data_dir=real_data_dir,
                keep_data=real_keep_data,
            )
            for mode in ("fts", "vector", "hybrid")
        )
        if strategy_set == "real+fts5":
            strategies.append(SqliteFtsStrategy(source="facts"))
        if subject_control:
            subject_strategy = MemoryStackStrategy(
                "hybrid",
                model_name=real_model,
                model_dim=real_model_dim,
                cache_dir=real_model_cache,
                data_dir=real_data_dir,
                keep_data=real_keep_data,
                question_subject=True,
            )
            subject_strategy.name = "memory-hybrid-subject"
            strategies.append(subject_strategy)
        try:
            return evaluate_dataset_with_strategies(
                strategies,
                corpus,
                questions,
                policy=policy,
                backend="real-memory-stack",
                backend_notice=REAL_NOTICE,
            )
        finally:
            for strategy in strategies:
                close = getattr(strategy, "close", None)
                if callable(close):
                    close()
    raise ValueError(f"未知策略组合：{strategy_set}")


def _summary(payload: dict) -> str:
    review = payload["manual_review"]
    lines = [
        f"数据集：{payload['dataset']['stats']['questions']} 题（自动校验通过 "
        f"{review['auto_checked']} 题；人工确认 {review['confirmed']} 题；{review['label']}）",
        f"数据性质：{payload['meta']['ground_truth']}；后端：{payload['meta']['retrieval_backend']}",
        "策略指标（只统计检索轨道）：",
    ]
    for run in payload["runs"]:
        metrics = run["metrics"]
        flag = "" if metrics.get("backend") != "fake" else "（伪检索）"
        mrr = metrics.get("mrr_at_5")
        mrr_text = "—" if mrr is None else f"{mrr:.3f}"
        recall = metrics.get("recall_at_5")
        recall_text = "—" if recall is None else f"{recall:.3f}"
        lines.append(
            f"  {run['name']:<7}{flag} 检索题={metrics.get('retrieval_questions', 0)} "
            f"Recall@5={recall_text} MRR@5={mrr_text} "
            f"跨scope泄漏={metrics['cross_scope_leak_count']} "
            f"P95={metrics['latency_ms']['p95']:.2f}ms"
        )
    tracks = payload.get("tracks") or {}
    response = tracks.get("response") or {}
    if response.get("questions"):
        lines.append(
            f"回答轨道：{response.get('questions')} 题，状态 {response.get('status') or 'not_run'}"
            "（未真实运行生成回答：不给通过率，不从 Top5 推断）"
        )
    controls = payload["negative_controls"]
    detected = sum(1 for control in controls if control["detected"])
    lines.append(f"负向对照：{detected}/{len(controls)} 个策略在去掉 scope 后抓到泄漏")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="长期记忆 82 题评测")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--profile",
        choices=("synthetic", "production"),
        default="synthetic",
        help="synthetic 只接受合成样本；production 允许真实材料但强制 provenance/evidence/probe_check",
    )
    parser.add_argument(
        "--strategies",
        choices=("fake", "fake+fts5", "fts5", "real", "real+fts5"),
        default="fake",
        help=(
            "fake=内置伪检索；fts5=真实 SQLite FTS5 基线；fake+fts5=同场对比；"
            "real=真实记忆栈（FTS5＋嵌入式 Qdrant＋真实嵌入）；real+fts5=再加 3-gram FTS5 参考"
        ),
    )
    parser.add_argument(
        "--real-model",
        default="BAAI/bge-small-zh-v1.5",
        help="--strategies real 使用的嵌入模型（须与线上 AGENT_MEMORY_EMBEDDING_MODEL 一致）",
    )
    parser.add_argument("--real-model-dim", type=int, default=512)
    parser.add_argument(
        "--real-model-cache",
        default=None,
        help="FastEmbed 模型缓存目录（离线机器指到已缓存的 .model-cache）",
    )
    parser.add_argument(
        "--real-data-dir",
        default=None,
        help="真实记忆栈的临时数据目录（缺省每个策略自建临时目录，跑完删除）",
    )
    parser.add_argument(
        "--real-keep-data",
        action="store_true",
        help="保留 --real-data-dir 里的索引与 SQLite（排障用）",
    )
    parser.add_argument(
        "--fts5-source",
        choices=("facts", "messages"),
        default="facts",
        help="真实 FTS5 索引的对象：抽取后的事实，或原文消息再映射回事实",
    )
    parser.add_argument(
        "--no-source-copy-check",
        action="store_true",
        help="关闭\"题面不得照抄原文\"的自动校验（默认开启）",
    )
    parser.add_argument("--source-copy-threshold", type=float, default=None)
    parser.add_argument(
        "--allow-partial-categories",
        action="store_true",
        help="允许数据集只覆盖部分题型（单元测试用；正式集必须九类齐全）",
    )
    parser.add_argument(
        "--review-file",
        default=None,
        help="外部人工复核单（如 manual-review-round1.json）：把轮次/通过/待修订写进报告",
    )
    parser.add_argument(
        "--accept-review-confirmations",
        action="store_true",
        help=(
            "按 --review-file 的 confirmed_ids 放行 manual_review=confirmed（修订版数据集用）；"
            "复核单之外出现的 confirmed 仍会报错"
        ),
    )
    parser.add_argument(
        "--dataset-revision",
        default=None,
        help="数据集修订标签（如 round2）：写进报告，说明本表算的是哪一版数据集",
    )
    parser.add_argument(
        "--sweep-vector-floor",
        default=None,
        help=(
            "对 vector_floor 做有界扫参，逗号分隔（如 0.35,0.45,0.55,0.65,0.75）；"
            "只对带向量通道的策略组合生效，扫参与同场指标同一次运行、索引只建一次"
        ),
    )
    parser.add_argument(
        "--sweep-coverage",
        default=None,
        help=(
            "可选：同时扫 FTS 强命中的覆盖门，逗号分隔（如 0.2,0.3,0.4,0.5）；"
            "用来判断 FTS 候选是否被覆盖门误杀，两维组合全部进报告"
        ),
    )
    parser.add_argument(
        "--subject-control",
        action="store_true",
        help=(
            "真实记忆栈加一组\"用题面已知 subject_id\"的对照行（默认记忆栈不猜人物）；"
            "只对 --strategies real/real+fts5 生效"
        ),
    )
    args = parser.parse_args(argv)

    floors: tuple[float, ...] = ()
    if args.sweep_vector_floor:
        try:
            floors = tuple(float(part) for part in args.sweep_vector_floor.split(",") if part.strip())
        except ValueError:
            print("--sweep-vector-floor 必须是逗号分隔的数字")
            return 2
        if not floors or any(value < 0.0 or value > 1.0 for value in floors):
            print("--sweep-vector-floor 的每个阈值都必须在 0..1 之间（有界扫参）")
            return 2
    if floors and args.strategies not in ("fake", "real", "real+fts5"):
        print("--sweep-vector-floor 需要一个带向量通道的策略组合（fake / real / real+fts5）")
        return 2
    coverage_floors: tuple[float, ...] = ()
    if args.sweep_coverage:
        try:
            coverage_floors = tuple(
                float(part) for part in args.sweep_coverage.split(",") if part.strip()
            )
        except ValueError:
            print("--sweep-coverage 必须是逗号分隔的数字")
            return 2
        if not coverage_floors or any(value < 0.0 or value > 1.0 for value in coverage_floors):
            print("--sweep-coverage 的每个阈值都必须在 0..1 之间（有界扫参）")
            return 2
        if not floors:
            print("--sweep-coverage 必须与 --sweep-vector-floor 同时使用")
            return 2
    if args.subject_control and args.strategies not in ("real", "real+fts5"):
        print("--subject-control 只对真实记忆栈有效（fake 策略没有真实人物过滤）")
        return 2

    if args.strategies in ("real", "real+fts5"):
        # 真实栈需要 qdrant-edge-py（qdrant_edge）与 fastembed；缺依赖时给退出码 2 而不是半途崩。
        import importlib.util

        missing = [
            name
            for name in ("qdrant_edge", "fastembed")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            print(
                "真实记忆栈需要额外依赖：{}。请在安装了打包 wheel 的 [memory] 可选依赖的环境中运行。"
                .format("、".join(missing))
            )
            return 2

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    corpus_path = dataset_dir / "corpus.json"
    questions_path = dataset_dir / "questions.json"

    corpus = load_corpus(corpus_path)
    questions = load_questions(questions_path)
    production = args.profile == "production"
    if args.accept_review_confirmations and not args.review_file:
        print("--accept-review-confirmations 必须同时给 --review-file（确认只能由复核单驱动）")
        return 2
    review_round = None
    if args.review_file:
        try:
            review_round = load_review_round(Path(args.review_file).expanduser())
        except ValueError as exc:
            print(f"复核单无法使用：{exc}")
            return 2
        if args.dataset_revision:
            review_round["dataset_revision"] = args.dataset_revision
    validation_kwargs: dict = {"require_all_categories": not args.allow_partial_categories}
    if production:
        validation_kwargs.update(
            require_synthetic=False,
            check_source_copy=not args.no_source_copy_check,
            require_pending_review=True,
        )
        if args.accept_review_confirmations:
            validation_kwargs["allowed_confirmed"] = (review_round or {}).get("confirmed_ids") or []
        if args.source_copy_threshold is not None:
            validation_kwargs["source_copy_threshold"] = args.source_copy_threshold
    validation = validate_dataset(corpus, questions, **validation_kwargs)

    dataset_files = {
        "corpus": str(corpus_path),
        "questions": str(questions_path),
    }
    ground_truth = "production" if production else "synthetic"
    if not validation.ok:
        payload = {
            "meta": {
                "generated_at": _now(),
                "ground_truth": ground_truth,
                "dataset_profile": validation.stats.get("profile"),
                "dataset_files": dataset_files,
                "retrieval_backend": "none",
                "retrieval_notice": "数据集校验未通过，未运行任何检索策略。",
            },
            "dataset": validation.as_dict(),
            "manual_review": {
                "confirmed": validation.stats.get("manual_confirmed", 0),
                "pending": validation.stats.get("pending_review", 0),
                "auto_checked": validation.stats.get("auto_checked", 0),
                "label": "待复核数据集",
            },
            "runs": [],
            "tracks": {},
            "category_breakdown": {},
            "scope_breakdown": {},
            "negative_controls": [],
            "scope_on_gate_off_references": [],
            "pending_integration": [],
        }
        _write(out_dir / "report.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        _write(out_dir / "report.md", render_markdown_report(payload) + "\n")
        print("数据集校验未通过，未运行评测：")
        for error in validation.errors[:20]:
            print(f"  - {error.code} {error.subject} {error.detail}")
        print(f"校验报告已写入 {out_dir / 'report.md'}")
        return 2

    policy = EvalPolicy(top_k=args.top_k)
    comparison = _build_comparison(
        corpus,
        questions,
        policy,
        args.strategies,
        fts5_source=args.fts5_source,
        real_model=args.real_model,
        real_model_dim=args.real_model_dim,
        real_model_cache=args.real_model_cache,
        real_data_dir=args.real_data_dir,
        real_keep_data=args.real_keep_data,
        subject_control=args.subject_control,
    )

    floor_sweep = None
    if floors:
        if args.strategies == "fake":
            sweep_strategy = HybridStrategy()
        else:
            sweep_strategy = MemoryStackStrategy(
                "hybrid",
                model_name=args.real_model,
                model_dim=args.real_model_dim,
                cache_dir=args.real_model_cache,
                data_dir=args.real_data_dir,
                keep_data=args.real_keep_data,
            )
        try:
            sweep = sweep_vector_floor(
                sweep_strategy,
                corpus,
                questions,
                floors,
                base_policy=policy,
                coverage_floors=coverage_floors,
            )
        finally:
            close = getattr(sweep_strategy, "close", None)
            if callable(close):
                close()
        floor_sweep = sweep.as_dict()

    payload = build_report(
        validation,
        comparison,
        generated_at=_now(),
        dataset_files=dataset_files,
        ground_truth=ground_truth,
        provenance=corpus.get("provenance") or {},
        review_round=review_round,
        floor_sweep=floor_sweep,
    )
    _write(out_dir / "report.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _write(out_dir / "report.md", render_markdown_report(payload) + "\n")
    print(_summary(payload))
    print(f"报告：{out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
