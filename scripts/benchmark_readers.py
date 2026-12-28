"""Benchmark the same five-column CSV audit in fresh Pandas and Dask processes."""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHUNK_ROWS = 200_000
BLOCK_BYTES = 8 * 1024**2
THREADS = 2
COLUMNS = ["time", "user_id", "item_id", "item_category", "behavior_type"]
ACTIONS = ["views", "favorites", "carts", "purchases"]
METRICS = ["rows", *ACTIONS, *(f"null_{field}" for field in COLUMNS)]
ENGINES = ("Pandas", "Dask")
SCHEMA = dict.fromkeys(COLUMNS, "string[pyarrow]")


def _counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one additive record so partition sizes cannot change the answer."""
    values = frame["behavior_type"].value_counts()
    record = [len(frame), *(int(values.get(str(i), 0)) for i in range(1, 5))]
    record.extend(int(frame[field].isna().sum()) for field in COLUMNS)
    return pd.DataFrame([record], columns=METRICS, dtype="int64")


def _worker(engine: str, source: Path) -> None:
    """Measure CSV parsing and aggregation only. RSS includes imports."""
    if engine == "Pandas":
        start = time.perf_counter()
        totals = pd.Series(0, index=METRICS, dtype="int64")
        partitions = 0
        with pd.read_csv(
            source,
            usecols=COLUMNS,
            dtype=SCHEMA,
            chunksize=CHUNK_ROWS,
            engine="c",
            skip_blank_lines=False,
        ) as reader:
            for frame in reader:
                totals += _counts(frame).iloc[0]
                partitions += 1
                del frame
    else:
        import dask.dataframe as dd

        start = time.perf_counter()
        data = dd.read_csv(
            str(source),
            usecols=COLUMNS,
            dtype=SCHEMA,
            blocksize=BLOCK_BYTES,
            engine="c",
            skip_blank_lines=False,
        )
        partitions = data.npartitions
        totals = (
            data.map_partitions(_counts, meta=dict.fromkeys(METRICS, "int64"))
            .sum()
            .compute(scheduler="threads", num_workers=THREADS)
        )
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = peak / (1024**2 if sys.platform == "darwin" else 1024)
    print(
        json.dumps(
            {
                "engine": engine,
                "seconds": elapsed,
                "peak_mib": rss,
                "partitions": partitions,
                **{key: int(totals[key]) for key in METRICS},
            }
        )
    )


def _reference(root: Path) -> dict[str, int]:
    columns = ["raw_events", *(f"raw_{name}" for name in ACTIONS)]
    table = pd.read_parquet(
        root / "data/interim/base_tables/time_base.parquet", columns=columns
    )
    totals = table.sum()
    expected = {name: 0 for name in METRICS}
    expected["rows"] = int(totals.raw_events)
    for name in ACTIONS:
        expected[name] = int(totals[f"raw_{name}"])
    if not expected["rows"] or sum(expected[k] for k in ACTIONS) != expected["rows"]:
        raise ValueError("Step 9 time table does not reconcile.")
    return expected


def _run(source: Path, engine: str, controls: dict[str, int]) -> dict[str, object]:
    """Run an isolated worker and reject any mismatch before comparing speed."""
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            engine,
            "--source",
            str(source.resolve()),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    row: dict[str, object] = json.loads(result.stdout)
    bad = [name for name in METRICS if row[name] != controls[name]]
    if bad:
        raise ValueError(f"{engine} produced unexpected totals: {bad}")
    return row


def _measure(root: Path, repeats: int) -> pd.DataFrame:
    source = root / "data/raw/user_behavior.csv"
    before = source.stat()
    controls = _reference(root)
    records = []
    for iteration in range(repeats + 1):
        order = ENGINES if iteration % 2 else ENGINES[::-1]
        for position, engine in enumerate(order, start=1):
            print(f"Round {iteration} | {engine}", flush=True)
            row = _run(source, engine, controls)
            records.append({"round": iteration, "order": position, **row})
            print(
                f"PASS | {row['seconds']:.3f} s | {row['peak_mib']:.1f} MiB", flush=True
            )
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Input changed while running.")
    return pd.DataFrame(records)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.source)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = _measure(args.root, args.repeats)
    folder = args.root / "results/tables"
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "reader_benchmark.csv", index=False)
    _report(args.root, data)


def _report(root: Path, data: pd.DataFrame) -> None:
    """Write a reproducible local comparison based on measured rounds only."""
    current = data.loc[data["round"] > 0]
    summary = current.groupby("engine")[["seconds", "peak_mib"]].median()
    print(summary.to_string())
    p_time, p_mem = summary.loc["Pandas"]
    d_time, d_mem = summary.loc["Dask"]
    t_delta = d_time / p_time - 1
    m_delta = d_mem / p_mem - 1
    source = root / "data/raw/user_behavior.csv"
    first = data.iloc[0]
    repeats = int(current["round"].max())
    lines = [
        "# Google Shopping 项目 · Pandas 与 Dask 分块读取对比",
        "",
        "## 实测结论",
        "",
        f"以 Pandas 为基准，Dask 的中位耗时变化为 {t_delta:+.2%}，"
        f"峰值常驻内存的中位数变化为 {m_delta:+.2%}。"
        "这些差异只适用于下述单机配置与计数任务。",
        "",
        "| 方案 | 分块数 | 中位耗时（秒） | 耗时范围（秒） | 峰值内存中位数（MiB） |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ENGINES:
        sample = current[current.engine == name]
        elapsed = sample.seconds
        lines.append(
            f"| {name} | {int(sample.partitions.iloc[0])} | {elapsed.median():.3f} | "
            f"{elapsed.min():.3f}–{elapsed.max():.3f} | "
            f"{sample.peak_mib.median():.1f} |"
        )
    spans = current.groupby("engine").seconds.agg(["min", "max"])
    overlap = spans["min"].max() <= spans["max"].min()
    lines.append("")
    if overlap:
        lines.append("两种方案的耗时范围有重叠，当前样本不足以确认稳定的速度优势。")
    if p_mem < d_mem and (overlap or p_time < d_time):
        lines.append(
            "本次建议继续使用 Pandas 分块处理，保留 Dask 作为数据规模扩大后的对照方案。"
        )
    elif d_mem < p_mem and (overlap or d_time < p_time):
        lines.append("本次测量中 Dask 峰值内存更低，可优先复测这一方案。")
    else:
        lines.append("耗时和内存表现各有取舍，需根据机器资源和业务时限选择。")
    lines.extend(
        [
            "",
            "## 数据与正确性",
            "",
            f"输入为 user_behavior.csv，文件大小 {source.stat().st_size/1024**2:.2f} MiB。"
            f"每次完整扫描 {int(first['rows']):,} 行，读取全部五列。"
            "所有轮次均与小时表的原始行为总数、分项计数一致，五列缺失数均为零。",
            "",
            "| 浏览 | 收藏 | 加购 | 购买 |",
            "|---:|---:|---:|---:|",
            "| " + " | ".join(f"{int(first[k]):,}" for k in ACTIONS) + " |",
            "",
            "## 实验设计",
            "",
            f"- 环境为 {platform.system()} {platform.machine()}，"
            f"Python {platform.python_version()}，"
            f"Pandas {pd.__version__}，Dask {version('dask')}，"
            f"PyArrow {version('pyarrow')}。",
            f"- Pandas 按 {CHUNK_ROWS:,} 行顺序处理。Dask 按 {BLOCK_BYTES/1024**2:.0f} MiB"
            f" 目标大小分区，使用 {THREADS} 个工作线程。两边均用 C 解析器和 Arrow 字符串。",
            f"- 每个方案预热一次，再交替执行 {repeats} 轮。每次用独立进程，未清空系统文件缓存。",
            "- 计时从读取 CSV 前开始，到分块计数并汇总完成时结束，包含 Dask 实际计算，"
            "不含进程启动、依赖导入及报告写入。峰值 RSS 包含解释器和库的内存，按进程统计。",
            "- 同一分块内统计行数、四类行为频次和各字段缺失数，再将各块的结果相加。"
            "不同块中的同一用户可能重复出现，独立用户数不能照此累加。",
            "",
            "## 逐轮结果",
            "",
            "| 轮次 | 执行顺序 | 方案 | 耗时（秒） | 峰值内存（MiB） |",
            "|---:|---:|---|---:|---:|",
        ]
    )
    for row in current.itertuples():
        lines.append(
            f"| {row.round} | {row.order} | {row.engine} | "
            f"{row.seconds:.3f} | {row.peak_mib:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 适用范围与复现",
            "",
            "两种方案的分区大小与调度方式不同。本次没有测量全局去重、排序或跨表连接，"
            "也没有测试多机集群。处理更大的数据时，应按真实任务另行复测。",
            "",
            "在项目根目录运行 python scripts/benchmark_readers.py。"
            "逐轮结果保存到 results/tables/reader_benchmark.csv，轮次 0 为预热，已从统计中排除。",
            "",
        ]
    )
    folder = root / "docs"
    folder.mkdir(exist_ok=True)
    report = folder / "pandas_vs_dask.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"PASS | {report}")


if __name__ == "__main__":
    _main()
