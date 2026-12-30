"""Reconcile the Stage 1 CSV and Parquet inputs, then write a Chinese report."""

import argparse
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

# isort: split
import build_base_tables as base
from check_duplicates import CATEGORY, CHUNK_SIZE, KEY, _partition
from check_outliers import flag_activity
from preprocess_data import SCHEMA, TIME_FORMAT, _validate

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"views": "浏览", "favorites": "收藏", "carts": "加购", "purchases": "购买"}


def _compare_bucket(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    """Check each key and multiplicity independently of row ordering."""
    _validate(raw)
    if clean.duplicated(KEY).any() or clean.isna().any().any():
        raise ValueError("Duplicate key or null in the processed data.")
    fields = KEY + [CATEGORY]
    expected = raw.groupby(fields, sort=False).size().reset_index(name="expected")
    if expected.duplicated(KEY).any():
        raise ValueError("One four-field key has conflicting categories.")
    expected["time"] = pd.to_datetime(expected["time"], format=TIME_FORMAT)
    expected["behavior_type"] = expected["behavior_type"].astype("uint8")
    paired = expected.merge(clean, on=fields, how="inner", sort=False)
    if len(paired) != len(expected) or len(paired) != len(clean):
        raise ValueError("A source key or category differs from the cleaned table.")
    if not paired["expected"].eq(paired["behavior_count"]).all():
        raise ValueError("Incorrect behavior_count in the cleaned table.")


def _audit_source(source: Path, clean: Path, category: Path) -> Counter[str]:
    """Replay the partition layout of preprocess_data and check all events."""
    with TemporaryDirectory() as tmp, pq.ParquetFile(clean) as parquet:
        parts = Path(tmp)
        totals = _partition(source, parts, CHUNK_SIZE)
        paths = sorted(parts.iterdir())
        people: Counter[str] = Counter()
        buyers: Counter[str] = Counter()
        if parquet.num_row_groups != len(paths) or not parquet.schema_arrow.equals(
            SCHEMA
        ):
            raise ValueError("Expected the original Step 8 schema and row groups.")
        for i, path in enumerate(paths):
            events = parquet.read_row_group(i).to_pandas()
            _compare_bucket(pd.read_parquet(path), events)
            # Each user belongs to a single verified user partition. Count
            # category-user pairs here, independently of the category builder.
            people.update(events.groupby(CATEGORY)["user_id"].nunique().to_dict())
            purchases = events.loc[events.behavior_type.eq(4)]
            buyers.update(purchases.groupby(CATEGORY)["user_id"].nunique().to_dict())
            totals["groups"] += int(events["behavior_count"].gt(1).sum())
            totals["keys"] += len(events)
            totals["weighted"] += int(events["behavior_count"].sum())
    summary = pd.read_parquet(category).set_index(CATEGORY)
    if (
        not summary.index.is_unique
        or summary.distinct_users.to_dict() != dict(people)
        or summary.distinct_buyers.to_dict() != {c: buyers[c] for c in people}
    ):
        raise ValueError("Distinct category users or buyers do not reconcile.")
    if totals["rows"] != totals["weighted"]:
        raise ValueError("CSV row counts do not reconcile.")
    return totals


def _outlier_lines(interim: Path, users: pd.DataFrame) -> list[str]:
    """Recalculate thresholds and compare with the stored user flags."""
    indexed = users.set_index("user_id").sort_index()
    counts = indexed[["raw_events", "unique_events"]].copy()
    counts["excess_events"] = counts.raw_events - counts.unique_events
    summary, review = flag_activity(counts)
    flags = pd.read_parquet(interim / "user_activity_flags.parquet")
    stored = flags.set_index("user_id").sort_index()
    if not review.equals(stored[review.columns]):
        raise ValueError("Step 7.4 counts or flags do not match the user table.")
    if not review[base.FLAGS].equals(indexed[base.FLAGS]):
        raise ValueError("User table has stale flags.")
    lines = [
        "按每位用户在观察期的行为次数计算。IQR 使用 1.5 倍四分位距，"
        "3σ 使用总体标准差。严格越过上下界才标记，边界值保留。",
        "",
        "| 口径 | 规则 | 下限 | 上限 | 低于下限 | 高于上限 | 标记占比 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        scope = "原始" if row.metric == "raw_events" else "去重"
        method = "IQR" if row.method == "iqr" else "3σ"
        lines.append(
            f"| {scope} | {method} | {row.lower:,.2f} | {row.upper:,.2f} | "
            f"{row.low_users:,} | {row.high_users:,} | {row.pct:.2f}% |"
        )
    changes = int((review.raw_events_iqr != review.unique_events_iqr).sum())
    lines.extend(
        [
            "",
            f"两种计数口径下，{changes:,} 名用户的 IQR 标记发生变化。"
            "高活跃本身不能判定为异常流量，本次保留全部用户。",
        ]
    )
    return lines


def _table_lines(folder: Path, totals: Counter[str]) -> list[str]:
    lines = [
        "| 表 | 每行代表 | 行数 | 文件大小 | 核对 |",
        "|---|---|---:|---:|---|",
    ]
    units = {
        "user_id": "一位用户",
        "item_id": "一件商品",
        "item_category": "一个商品类目",
        "time": "一个有行为的小时",
    }
    for key, name in base.DIMENSIONS.items():
        path = folder / f"{name}.parquet"
        n = base._check(path, key, totals)
        size = path.stat().st_size / 1024**2
        lines.append(f"| {name} | {units[key]} | {n:,} | {size:.2f} MiB | 通过 |")
    return lines


def _behavior_lines(totals: Counter[str]) -> list[str]:
    lines = [
        "| 行为 | CSV 记录数 | 原始占比 | 去重键数 | 合并行数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for field, label in LABELS.items():
        raw = totals[f"raw_{field}"]
        keys = totals[f"unique_{field}"]
        lines.append(
            f"| {label} | {raw:,} | {raw/totals['raw_events']:.2%} | "
            f"{keys:,} | {raw-keys:,} |"
        )
    raw, unique = totals["raw_events"], totals["unique_events"]
    lines.append(f"| 合计 | {raw:,} | 100.00% | {unique:,} | {raw-unique:,} |")
    return lines


def generate_report(root: Path) -> Path:
    """Validate inputs and atomically refresh the generated report.

    Args:
        root: Project folder with the original outputs of Steps 7.4, 8 and 9.

    Returns:
        Path of the generated Markdown report.

    Raises:
        ValueError: A check failed. An earlier successful report is left untouched.
    """
    raw = root / "data/raw/user_behavior.csv"
    clean = root / "data/processed/user_behavior_clean.parquet"
    interim = root / "data/interim"
    folder = interim / "base_tables"
    stat = raw.stat()
    with raw.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    category = folder / "category_base.parquet"
    audit = _audit_source(raw, clean, category)
    base.check_category_items(category, folder / "item_base.parquet")
    totals = base._source_totals(clean)
    rows, keys = audit["rows"], audit["keys"]
    if (rows, keys) != (totals["raw_events"], totals["unique_events"]):
        raise ValueError("Input and output control totals differ.")
    table_lines = _table_lines(folder, totals)
    users = pd.read_parquet(folder / "user_base.parquet")
    hours = pd.read_parquet(folder / "time_base.parquet")
    start, end = hours.time.min(), hours.time.max()
    missing = len(pd.date_range(start, end, freq="h").difference(hours.time))
    extra = rows - keys
    source_mb = stat.st_size / 1024**2
    clean_mb = clean.stat().st_size / 1024**2
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    buyers = int(users.unique_purchases.gt(0).sum())
    repeated_views = totals["raw_views"] - totals["unique_views"]
    view_note = (
        f"浏览记录占全部合并行的 {repeated_views/extra:.2%}。"
        if extra
        else "未发现需要合并的行为。"
    )
    lines = [
        "# Google Shopping 用户行为数据质量报告",
        "",
        f"**全量核对通过**　生成时间 {now}",
        "",
        f"观察期从 {start:%Y-%m-%d %H} 时至 {end:%Y-%m-%d %H} 时，"
        f"沿用源文件的小时值，未作时区换算。共 {len(hours):,} 个活跃小时，"
        f"首尾之间无记录的小时数为 {missing:,}。",
        "",
        "## 1. 数据完整性与唯一性",
        "",
        f"逐批检查全部 {rows:,} 行。五个必填字段未发现缺失。"
        "三类 ID 均为数字字符串，行为码均在 1–4 范围内，日期及整小时格式有效。",
        "",
        f"以用户、商品、行为类型、小时为键，共 {keys:,} 个唯一键，"
        f"其中 {audit['groups']:,} 组出现多次。同键类目冲突为 0 组。"
        f"合并 {extra:,} 行，占原始行数的 {extra/rows:.4%}。",
        "",
        f"每批 {CHUNK_SIZE:,} 行。仅在批内去重会识别 {audit['within']:,} 行，"
        f"漏掉 {extra-audit['within']:,} 行。按用户分区后，逐键核对商品类目与出现次数，"
        f"behavior_count 合计为 {audit['weighted']:,}。",
        "",
        f"CSV 为 {source_mb:.2f} MiB，清洗后的 Parquet 为 {clean_mb:.2f} MiB，"
        f"体积变化为 {clean_mb/source_mb-1:+.2%}。变化来自合并、列类型和压缩的共同作用。",
        "",
        "## 2. 行为分布",
        "",
        *_behavior_lines(totals),
        "",
        view_note + "一小时内可能发生多次真实浏览，分析兴趣强度时应保留原始频次。",
        "",
        f"在 {len(users):,} 位用户中，{buyers:,} 位发生过购买，占 {buyers/len(users):.2%}。"
        "表内占比的分母为原始行为记录数。按小时合并可能包含多次真实操作，"
        "购买行为记录数不能直接解释为订单数。",
        "",
        "## 3. 活跃度异常标记",
        "",
        *_outlier_lines(interim, users),
        "",
        "## 4. 中间表一致性",
        "",
        *table_lines,
        "",
        "逐表检查主键、空值、行内加总、两种口径下的总数及四类行为分项。"
        "按类目复核商品数、行为总数、交互人数和购买人数。四张表覆盖完整观察期。预测未来购买时应按预测截止时间重新聚合历史记录。",
        "",
        "## 5. 复核信息",
        "",
        f"- 原始文件 user_behavior.csv，共 {stat.st_size:,} 字节。",
        f"- SHA-256 指纹为 `{digest}`。",
        "- 在项目根目录运行 `python scripts/generate_quality_report.py` 重新核对。",
        "",
    ]
    if raw.stat().st_mtime_ns != stat.st_mtime_ns:
        raise ValueError("The input changed during the audit.")
    target = root / "results/data_quality_report.md"
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.write_text("\n".join(lines), encoding="utf-8")
        staged.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit CSV and Parquet data.")
    parser.add_argument("--root", type=Path, default=ROOT)
    print(f"PASS | {generate_report(parser.parse_args().root)}")
