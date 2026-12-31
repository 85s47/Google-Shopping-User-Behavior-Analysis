"""Step 40: five historical category features. No target columns are read."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# isort: split
import build_item_features as item
import build_pair_features as pair
import build_user_features as user

REPORT = user.REPORT.with_name("category_features_audit.csv")
NAME = "category_features_7d.parquet"
CAT = "item_category"
KEY = ["cutoff", CAT]
FEATURES = [
    "cat_events_7d",
    "cat_buyer_share_7d",
    "cat_item_count_7d",
    "cat_users_7d",
    "cat_buyers_7d",
]


def read_ref(path: Path, cols: list[str], t: pd.Timestamp) -> pd.DataFrame:
    """Load only the selected feature columns of one historical snapshot."""
    return pq.read_table(
        path, columns=cols, filters=[("cutoff", "==", t.to_pydatetime())]
    ).to_pandas()


def history_rollup(source: Path, t: pd.Timestamp, size: int):
    """Collapse complete items per block, then deduplicate users across blocks."""
    clock = ds.field("time")
    start = t - user.WEEK
    history = item.read_sorted(
        source,
        item.IDS + [CAT, "time", "behavior_type", "behavior_count"],
        (clock >= start.to_pydatetime()) & (clock < t.to_pydatetime()),
        size,
    )
    hours = pd.date_range(start, t, freq="h", inclusive="left")
    if set(history["time"].unique().to_pylist()) != set(hours.to_pydatetime()):
        raise ValueError("Incomplete category history")
    partial = []
    products = []
    for d in item.blocks(history, size):
        if d.behavior_count.lt(1).any() or not d.behavior_type.isin([1, 2, 3, 4]).all():
            raise ValueError("Invalid history")
        products.append(d[["item_id", CAT]].drop_duplicates())
        d["bought"] = d.behavior_type.eq(4)
        d["events"] = d.behavior_count.astype("int64")
        partial.append(
            d.groupby([CAT, "user_id"], sort=False, as_index=False).agg(
                events=("events", "sum"), bought=("bought", "max")
            )
        )
    mapping = pd.concat(products, ignore_index=True)
    if not mapping.item_id.is_unique:
        raise ValueError("Conflicting item categories")
    people = (
        pd.concat(partial, ignore_index=True)
        .groupby([CAT, "user_id"], as_index=False, sort=False)
        .agg(events=("events", "sum"), bought=("bought", "max"))
    )
    return people, mapping


def verify(people: pd.DataFrame, mapping: pd.DataFrame, local: Path, t: pd.Timestamp):
    """Verify keys, raw counts and buyer membership without summing item audiences."""
    users = read_ref(
        local / "user_features_7d.parquet",
        ["user_id", "user_events_7d", "user_cats_7d"],
        t,
    )
    totals = people.groupby("user_id").agg(
        user_events_7d=("events", "sum"), user_cats_7d=(CAT, "size")
    )
    if not totals.equals(users.set_index("user_id").sort_index()):
        raise ValueError("Step 37 user totals mismatch")
    items = read_ref(
        local / item.OUTPUT.name, ["item_id", CAT, "item_users_7d", "item_buyers_7d"], t
    )
    if (
        not mapping.set_index("item_id")[CAT]
        .sort_index()
        .equals(items.set_index("item_id")[CAT].sort_index())
    ):
        raise ValueError("Step 39 item mapping mismatch")
    pairs = read_ref(
        local / pair.X_NAME, ["user_id", "item_id", CAT, "pair_bought_7d"], t
    )
    if (
        pairs.duplicated(pair.PAIR).any()
        or pairs.isna().any().any()
        or not pairs.pair_bought_7d.isin([0, 1]).all()
        or not pairs.item_id.map(items.set_index("item_id")[CAT]).eq(pairs[CAT]).all()
    ):
        raise ValueError("Invalid Step 38 candidate pairs")
    counts = pairs.groupby("item_id").agg(
        item_users_7d=("user_id", "size"), item_buyers_7d=("pair_bought_7d", "sum")
    )
    ref = items.set_index("item_id")[counts.columns].sort_index()
    if not counts.astype("int64").equals(ref):
        raise ValueError("Step 38/39 item counts mismatch")
    by_person = pairs.groupby([CAT, "user_id"]).pair_bought_7d.max().astype(bool)
    if not by_person.equals(people.set_index([CAT, "user_id"]).bought.sort_index()):
        raise ValueError("Step 38 category buyers mismatch")
    return len(pairs), int(pairs.pair_bought_7d.sum())


def window(source: Path, local: Path, t: pd.Timestamp, size: int):
    people, mapping = history_rollup(source, t, size)
    n_pairs, buyer_pairs = verify(people, mapping, local, t)
    x = people.groupby(CAT).agg(
        cat_events_7d=("events", "sum"),
        cat_users_7d=("user_id", "size"),
        cat_buyers_7d=("bought", "sum"),
    )
    x["cat_item_count_7d"] = mapping.groupby(CAT).size()
    x["cat_buyer_share_7d"] = x.cat_buyers_7d / x.cat_users_7d
    x["cutoff"] = t
    if (
        x.isna().any().any()
        or x.cat_item_count_7d.sum() != len(mapping)
        or not x.cat_buyer_share_7d.between(0, 1).all()
    ):
        raise ValueError("Invalid category features")
    audit = dict(
        cutoff=t.date(),
        categories=len(x),
        active_items=len(mapping),
        raw_events=int(x.cat_events_7d.sum()),
        user_item_pairs=n_pairs,
        user_category_pairs=len(people),
        buyer_item_pairs=buyer_pairs,
        buyer_category_pairs=int(x.cat_buyers_7d.sum()),
        categories_with_buyers=int(x.cat_buyers_7d.gt(0).sum()),
    )
    return x.reset_index()[KEY + FEATURES], audit


def run(
    source: Path = user.SOURCE,
    local: Path = user.LOCAL,
    report: Path = REPORT,
    batch_size: int = 100_000,
    cutoffs: tuple[str, ...] = user.CUTOFFS,
) -> None:
    """Write the local Parquet and anonymous audit after validating both windows."""
    dates = [pd.Timestamp(s) for s in cutoffs]
    if (
        batch_size < 1
        or not dates
        or len(set(dates)) != len(dates)
        or any(t != t.normalize() for t in dates)
    ):
        raise ValueError("Positive batch size and distinct midnight cutoffs required")
    frames = []
    rows = []
    for t in dates:
        print(f"Building category features at {t.date()}...", flush=True)
        x, row = window(source, local, t, batch_size)
        frames.append(x)
        rows.append(row)
    data = pd.concat(frames, ignore_index=True)
    audit = pd.DataFrame(rows)
    if data.duplicated(KEY).any():
        raise ValueError("Duplicate category keys")
    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=local) as tmp,
        TemporaryDirectory(dir=report.parent) as rd,
    ):
        staged = Path(tmp) / NAME
        csv = Path(rd) / report.name
        data.to_parquet(staged, index=False, compression="zstd")
        audit.to_csv(csv, index=False)
        staged.replace(local / NAME)
        csv.replace(report)
    print(audit.to_string(index=False))
    print(
        f"PASS | {len(FEATURES)} category features | {len(data):,} category-window rows"
    )
    print(f"Steps 37-39 reconciled | {local/NAME}")


if __name__ == "__main__":
    run()
