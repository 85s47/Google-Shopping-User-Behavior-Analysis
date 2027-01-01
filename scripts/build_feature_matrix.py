"""Step 45. Build an audited historical matrix, keeping targets separate."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# isort: split
import build_category_features as cat
import build_item_features as item
import build_pair_features as pair
import build_user_category_features as uc
import build_user_features as user

NAME = "feature_matrix_7d.parquet"
REPORT = user.REPORT.with_name("feature_matrix_audit.csv")
IDS = pair.KEY + [cat.CAT]
FEATURES = pair.FEATURES + user.FEATURES + item.FEATURES + cat.FEATURES + uc.FEATURES
TARGET = "buy_next_7d"
CART = "pair_cart_recency_h"
REPEAT = "item_repeat_share_7d"
SPECS = [
    ("user_features_7d.parquet", ["user_id"], user.FEATURES),
    (item.OUTPUT.name, ["item_id"], [cat.CAT] + item.FEATURES),
    (cat.NAME, [cat.CAT], cat.FEATURES),
    (uc.NAME, uc.IDS, uc.FEATURES),
]


def indexed(local, name, keys, fields, t):
    """Load a single snapshot. Never pass unspecified columns into the matrix."""
    d = cat.read_ref(local / name, keys + fields, t)
    if d.empty or d[keys].isna().any().any() or d[keys].eq("").any().any():
        raise ValueError(f"Empty or invalid keys in {name}")
    if d.duplicated(keys).any():
        raise ValueError(f"Duplicate keys in {name}")
    return d.set_index(keys)


def references(local, t):
    refs = [indexed(local, *spec, t) for spec in SPECS]
    users, items, categories, interests = refs
    shares = interests.groupby(level="user_id").uc_event_share_7d.sum()
    if not shares.sub(1).abs().le(1e-12).all():
        raise ValueError("Category shares must sum to one per user")
    if (
        users.user_events_7d.sum() != categories.cat_events_7d.sum()
        or users.user_items_7d.sum() != items.item_users_7d.sum()
        or users.user_items_7d.sum() != interests.uc_items_7d.sum()
    ):
        raise ValueError("Inconsistent snapshot totals")
    return refs


def positions(d, keys, index):
    """Return exactly one reference position per candidate, in candidate order."""
    k = d[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(d[keys])
    loc = index.get_indexer(k)
    if (loc < 0).any():
        raise ValueError(f"Unmatched keys for {keys}")
    return loc


def assemble(d, refs, counts):
    """Each reference was filtered by cutoff and has unique dimension keys."""
    parts = [d]
    for (_, keys, _), ref, count in zip(SPECS, refs, counts, strict=True):
        loc = positions(d, keys, ref.index)
        np.add.at(count, loc, 1)
        block = ref.take(loc).reset_index(drop=True)
        if cat.CAT in block:
            if not d.item_category.equals(block.pop(cat.CAT)):
                raise ValueError("Conflicting item category")
        parts.append(block)
    out = pd.concat(parts, axis=1)
    if list(out.columns) != IDS + FEATURES or not out[IDS].equals(d[IDS]):
        raise ValueError("Changed candidate keys or columns")
    mandatory = out.drop(columns=[CART, REPEAT])
    if (
        mandatory.isna().any().any()
        or not np.isfinite(
            out[FEATURES].select_dtypes(include="float").fillna(0).to_numpy()
        ).all()
    ):
        raise ValueError("Missing or non-finite required value")
    if (
        not out[CART].isna().eq(out.pair_cart_7d.eq(0)).all()
        or not out[REPEAT].isna().eq(out.item_buyers_7d.eq(0)).all()
        or not out[CART].dropna().between(1, 168).all()
        or not out.pair_cart_7d.eq(out.pair_carts_7d.gt(0)).all()
        or not out.pair_recency_h.between(1, 168).all()
    ):
        raise ValueError("Invalid recency or missing-value pattern")
    for col in FEATURES:
        if "share" in col and not out[col].dropna().between(0, 1).all():
            raise ValueError(f"Invalid ratio in {col}")
    return out


def window(local, t, size, expected, write):
    """Audit targets by key, independently of the order of either Parquet file."""
    refs = references(local, t)
    counts = [np.zeros(len(r), dtype=np.int64) for r in refs]
    labels = indexed(local, pair.Y_NAME, pair.PAIR, [TARGET], t)[TARGET]
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Invalid binary labels")
    seen = np.zeros(len(labels), dtype=bool)
    rows = positives = cart_null = repeat_null = 0
    scanner = ds.dataset(str(local / pair.X_NAME), format="parquet").scanner(
        columns=IDS + pair.FEATURES,
        filter=ds.field("cutoff") == t.to_pydatetime(),
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    )
    for batch in scanner.to_batches():
        if not len(batch):
            continue
        d = batch.to_pandas().reset_index(drop=True)
        loc = positions(d, pair.PAIR, labels.index)
        if seen[loc].any() or len(np.unique(loc)) != len(loc):
            raise ValueError("Duplicate candidate key")
        seen[loc] = True
        x = assemble(d, refs, counts)
        rows += len(x)
        positives += int(labels.iloc[loc].sum())
        cart_null += int(x[CART].isna().sum())
        repeat_null += int(x[REPEAT].isna().sum())
        write(x)
    if not seen.all() or rows != len(labels) or positives != labels.sum():
        raise ValueError("Candidate and label keys differ")
    for count, ref, field in zip(
        counts,
        refs,
        ["user_items_7d", "item_users_7d", None, "uc_items_7d"],
        strict=True,
    ):
        if not count.all() or (
            field and not np.array_equal(count, ref[field].to_numpy())
        ):
            raise ValueError("Dimension coverage mismatch")
    future = int(expected.future_purchase_pairs)
    if (
        rows != expected.candidate_pairs
        or positives != expected.positive_pairs
        or rows - positives != expected.negative_pairs
        or future < positives
        or future - positives != expected.missed_pairs
        or len(refs[0]) != expected.users
    ):
        raise ValueError("Step 38 audit mismatch")
    return dict(
        cutoff=t.date(),
        candidate_pairs=len(labels),
        matrix_rows=rows,
        features=len(FEATURES),
        positive_pairs=positives,
        negative_pairs=rows - positives,
        positive_pct=round(100 * positives / rows, 6),
        future_purchase_pairs=future,
        coverage_pct=round(100 * positives / future, 6) if future else None,
        cart_recency_nulls=cart_null,
        cart_recency_null_pct=round(100 * cart_null / rows, 6),
        repeat_share_nulls=repeat_null,
        repeat_share_null_pct=round(100 * repeat_null / rows, 6),
        other_nulls=0,
    )


def run(
    local: Path = user.LOCAL,
    report: Path = REPORT,
    reference: Path = pair.REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Publish only after all historical snapshots and key checks pass."""
    dates = [pd.Timestamp(v) for v in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(pd.isna(t) or t.tz is not None or t != t.normalize() for t in dates)
    ):
        raise ValueError("Expected positive batch size and distinct midnight cutoffs")
    audit = pd.read_csv(reference, parse_dates=["cutoff"]).set_index("cutoff")
    if not audit.index.is_unique or not all(t in audit.index for t in dates):
        raise ValueError("Step 38 audit cutoffs missing or duplicated")
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        staged = Path(tmp) / NAME
        csv = Path(rd) / report.name
        with ExitStack() as stack:
            writer = None

            def write(frame):
                nonlocal writer
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(staged, table.schema, compression="zstd")
                    )
                writer.write_table(table)

            rows = []
            for t in dates:
                print(f"Joining features at {t.date()}...", flush=True)
                rows.append(window(local, t, batch_size, audit.loc[t], write))
        summary = pd.DataFrame(rows)
        total = int(summary.matrix_rows.sum())
        meta = pq.read_metadata(staged)
        if meta.num_rows != total or meta.schema.names != IDS + FEATURES:
            raise ValueError("Unexpected output shape or schema")
        summary.to_csv(csv, index=False)
        staged.replace(local / NAME)
        csv.replace(report)
    print(summary.iloc[:, :9].to_string(index=False))
    print(
        f"PASS | {len(FEATURES)} features | {total:,} rows | "
        f"{int(summary.positive_pairs.sum()):,} positives"
    )
    print(f"Step 38 reconciled | Labels kept separate | {local/NAME}")


if __name__ == "__main__":
    run()
