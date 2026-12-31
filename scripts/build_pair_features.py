"""Historical user-item candidates, nine features and separate purchase labels."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# isort: split
import build_user_features as user

PAIR = ["user_id", "item_id"]
KEY = ["cutoff", *PAIR]
FEATURES = [
    "pair_views_7d",
    "pair_view_hours_7d",
    "pair_cart_7d",
    "pair_recency_h",
    "pair_favorites_7d",
    "pair_carts_7d",
    "pair_bought_7d",
    "pair_active_days_7d",
    "pair_cart_recency_h",
]
REPORT = user.REPORT.with_name("pair_features_audit.csv")
X_NAME = "pair_features_7d.parquet"
Y_NAME = "pair_labels_7d.parquet"


def user_blocks(history: pa.Table, size: int):
    """End blocks between users so no user-item group can straddle two writes."""
    if size < 1:
        raise ValueError("Positive block size required")
    ordered = history.sort_by([("user_id", "ascending")])
    ids = ordered["user_id"]
    left = 0
    while left < len(ordered):
        end = min(left + size, len(ordered))
        while end < len(ordered) and ids[end - 1].as_py() == ids[end].as_py():
            end += 1
        yield ordered.slice(left, end - left)
        left = end


def aggregate(block: pa.Table, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Only historical rows are accepted here. A missing last cart stays null."""
    d = block.to_pandas()
    if (
        d.empty
        or not d.time.between(cutoff - user.WEEK, cutoff, inclusive="left").all()
    ):
        raise ValueError("Outside history window")
    if d.isna().any().any() or not d.behavior_type.isin([1, 2, 3, 4]).all():
        raise ValueError("Invalid history")
    n = d.behavior_count.astype("int64")
    view = d.behavior_type.eq(1)
    cart = d.behavior_type.eq(3)
    d["views"] = n.where(view, 0)
    d["view_hour"] = d.time.where(view)
    d["fav"] = n.where(d.behavior_type.eq(2), 0)
    d["carts"] = n.where(cart, 0)
    d["cart_time"] = d.time.where(cart)
    d["bought"] = d.behavior_type.eq(4)
    d["day"] = d.time.dt.normalize()
    out = (
        d.groupby(PAIR, sort=True)
        .agg(
            item_category=("item_category", "first"),
            categories=("item_category", "nunique"),
            pair_views_7d=("views", "sum"),
            pair_view_hours_7d=("view_hour", "nunique"),
            pair_favorites_7d=("fav", "sum"),
            pair_carts_7d=("carts", "sum"),
            pair_bought_7d=("bought", "max"),
            pair_active_days_7d=("day", "nunique"),
            last=("time", "max"),
            last_cart=("cart_time", "max"),
        )
        .reset_index()
    )
    if not out.categories.eq(1).all():
        raise ValueError("Conflicting categories")
    out["cutoff"] = cutoff
    out["pair_bought_7d"] = out.pair_bought_7d.astype("int8")
    out["pair_cart_7d"] = out.pair_carts_7d.gt(0).astype("int8")
    hour = pd.Timedelta(hours=1)
    out["pair_recency_h"] = ((cutoff - out["last"]) // hour).astype("int16")
    out["pair_cart_recency_h"] = ((cutoff - out.last_cart) / hour).astype("Int16")
    out["pair_view_hours_7d"] = out.pair_view_hours_7d.astype("int16")
    out["pair_active_days_7d"] = out.pair_active_days_7d.astype("int8")
    x = out[KEY + ["item_category"] + FEATURES]
    age = x.pair_cart_recency_h
    if (
        x.duplicated(KEY).any()
        or not (
            x.pair_recency_h.between(1, 168)
            & x.pair_active_days_7d.between(1, 7)
            & x.pair_view_hours_7d.between(0, x.pair_views_7d)
            & x.pair_cart_7d.eq(age.notna())
            & (age.isna() | age.between(x.pair_recency_h, 168))
        ).all()
    ):
        raise ValueError("Inconsistent pair features")
    return x


def future_pairs(source: Path, t: pd.Timestamp) -> pd.DataFrame:
    """Project only purchases in [T,T+7d). Preserve text identifiers."""
    return pq.read_table(
        source,
        columns=PAIR + ["behavior_count"],
        filters=[
            ("time", ">=", t.to_pydatetime()),
            ("time", "<", (t + user.WEEK).to_pydatetime()),
            ("behavior_type", "=", 4),
        ],
    ).to_pandas()


def window(source, local, t, batch_size, write):
    """Cross-check Step 37 references and label candidates without expanding them."""
    history, buyers, purchases = user.read_window(source, t, batch_size)
    ref = pd.read_parquet(local / "user_features_7d.parquet")
    target = pd.read_parquet(local / "user_labels_7d.parquet")
    ref = ref.loc[ref.cutoff.eq(t)].sort_values("user_id").reset_index(drop=True)
    target = (
        target.loc[target.cutoff.eq(t)].sort_values("user_id").reset_index(drop=True)
    )
    actual = user.aggregate(history, t)
    if (
        not actual.equals(ref[actual.columns])
        or not actual[user.KEY].equals(target[user.KEY])
        or not target.user_buy_next_7d.eq(actual.user_id.isin(buyers)).all()
    ):
        raise ValueError("Step 37 user table mismatch")
    future = future_pairs(source, t)
    if set(future.user_id) != buyers or future.behavior_count.sum() != purchases:
        raise ValueError("Future purchase mismatch")
    hits = pd.MultiIndex.from_frame(future[PAIR].drop_duplicates())
    ref = ref.set_index("user_id")
    total = positives = 0
    for block in user_blocks(history, batch_size):
        x = aggregate(block, t)
        groups = x.groupby("user_id")
        sizes = groups.size()
        expected = ref.loc[sizes.index]
        if not (
            sizes.eq(expected.user_items_7d).all()
            and groups.pair_cart_7d.sum().eq(expected.user_cart_items_7d).all()
            and groups.pair_recency_h.min().eq(expected.user_recency_h).all()
        ):
            raise ValueError("User-item counts disagree with Step 37")
        y = x[KEY].copy()
        y["buy_next_7d"] = pd.MultiIndex.from_frame(x[PAIR]).isin(hits).astype("int8")
        total += len(x)
        positives += int(y.buy_next_7d.sum())
        write(x, y)
    if total != ref.user_items_7d.sum() or positives > len(hits):
        raise ValueError("Candidate counts disagree")
    return dict(
        cutoff=t.date(),
        users=len(ref),
        candidate_pairs=total,
        future_purchase_pairs=len(hits),
        positive_pairs=positives,
        negative_pairs=total - positives,
        missed_pairs=len(hits) - positives,
        positive_pct=100 * positives / total,
        coverage_pct=100 * positives / len(hits) if len(hits) else None,
    )


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Stage both Parquets and the anonymous audit until every window passes."""
    dates = [pd.Timestamp(s) for s in cutoffs]
    if (
        not dates
        or len(set(dates)) != len(dates)
        or any(t != t.normalize() for t in dates)
    ):
        raise ValueError("Distinct midnight cutoffs required")
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        folder = Path(tmp)
        rows = []
        with ExitStack() as stack:
            writers = {}

            def write(x, y):
                for name, df in ((X_NAME, x), (Y_NAME, y)):
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    if name not in writers:
                        writers[name] = stack.enter_context(
                            pq.ParquetWriter(
                                folder / name, table.schema, compression="zstd"
                            )
                        )
                    writers[name].write_table(table)

            for t in dates:
                print(f"Building pair features at {t.date()}...", flush=True)
                rows.append(window(source, local, t, batch_size, write))
        audit = pd.DataFrame(rows).round(6)
        count = int(audit.candidate_pairs.sum())
        for name in (X_NAME, Y_NAME):
            if pq.read_metadata(folder / name).num_rows != count:
                raise ValueError("Incomplete Parquet output")
        staged = Path(rd) / report.name
        audit.to_csv(staged, index=False)
        for name in (X_NAME, Y_NAME):
            (folder / name).replace(local / name)
        staged.replace(report)
    print(audit.to_string(index=False))
    print(f"PASS | {len(FEATURES)} pair features | {count:,} candidate rows")


if __name__ == "__main__":
    run()
