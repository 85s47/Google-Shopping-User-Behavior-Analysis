"""Step 46. Descriptive quality audits and training-only variance screening."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# isort: split
import build_feature_matrix as matrix
import build_user_features as user

PROFILE = "feature_quality_7d.csv"
SCREEN = "feature_variance_review.csv"
LOW_VAR = 0.0001
DOMINANT_PCT = 99.0
HIGH_NULL_PCT = 90.0
CART, REPEAT = matrix.CART, matrix.REPEAT
QUANTILES = {
    "p01": 0.01,
    "p25": 0.25,
    "median": 0.5,
    "p75": 0.75,
    "p95": 0.95,
    "p99": 0.99,
}


def describe(counts: Counter, rows: int) -> dict:
    """Compute exact linear quantiles from frequencies without expanding rows."""
    n = sum(counts.values())
    if not 0 <= n <= rows or rows < 1:
        raise ValueError("Invalid row count")
    result = dict(
        rows=rows,
        valid=n,
        nulls=rows - n,
        null_pct=100 * (rows - n) / rows,
        distinct=len(counts),
        zeros=counts[0],
    )
    if not n:
        return result
    values = np.array(sorted(counts), dtype="float64")
    freq = np.array([counts[v] for v in values], dtype="int64")
    cumulative = np.cumsum(freq)
    mean = np.average(values, weights=freq)
    variance = np.average((values - mean) ** 2, weights=freq)
    span = values[-1] - values[0]
    result.update(
        zero_pct_valid=100 * counts[0] / n,
        mode=values[freq.argmax()],
        mode_pct_valid=100 * int(freq.max()) / n,
        mean=mean,
        std=np.sqrt(variance),
        variance=variance,
        minmax_variance=variance / span**2 if span else 0.0,
        minimum=values[0],
        maximum=values[-1],
    )
    for name, q in QUANTILES.items():
        rank = (n - 1) * q
        left = int(rank)
        lo, hi = values[
            np.searchsorted(cumulative, [left, min(left + 1, n - 1)], side="right")
        ]
        result[name] = lo + (rank - left) * (hi - lo)
    return result


def screen(stats: dict) -> dict:
    """Flag for review only. No column is dropped or transformed here."""
    distinct = stats["distinct"]
    return dict(
        all_missing=distinct == 0,
        constant_observed=distinct == 1,
        low_variance=distinct > 1 and stats["minmax_variance"] < LOW_VAR,
        dominant_value=distinct > 1 and stats["mode_pct_valid"] >= DOMINANT_PCT,
        high_missing=stats["null_pct"] >= HIGH_NULL_PCT,
    )


def validate(d: pd.DataFrame) -> None:
    """Check structural missingness and the domain of each observed feature."""
    if (
        d[matrix.IDS].isna().any().any()
        or d[matrix.IDS[1:]].eq("").any().any()
        or not d[CART].isna().eq(d.pair_cart_7d.eq(0)).all()
        or not d[REPEAT].isna().eq(d.item_buyers_7d.eq(0)).all()
    ):
        raise ValueError("Invalid key or structural missingness")
    for name in matrix.FEATURES:
        s = d[name]
        if not pd.api.types.is_numeric_dtype(s):
            raise ValueError(f"Non-numeric feature {name}")
        if name not in (CART, REPEAT) and s.isna().any():
            raise ValueError(f"Unexpected null in {name}")
        a = s.dropna().to_numpy(dtype="float64")
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"Invalid value in {name}")
        if "share" in name:
            if (a > 1).any():
                raise ValueError(f"Invalid share in {name}")
        elif (
            (a != np.floor(a)).any()
            or (name.endswith("recency_h") and ((a < 1) | (a > 168)).any())
            or (name.endswith("days_7d") and (a > 7).any())
            or (name in ("pair_cart_7d", "pair_bought_7d") and (a > 1).any())
        ):
            raise ValueError(f"Invalid count or interval in {name}")
    if not (
        d.pair_cart_7d.eq(d.pair_carts_7d.gt(0))
        & d.pair_view_hours_7d.le(d.pair_views_7d)
        & d.pair_view_hours_7d.le(168)
        & d.pair_active_days_7d.ge(1)
        & d.user_active_days_7d.ge(1)
        & d.user_buy_days_7d.le(d.user_active_days_7d)
        & d.item_buyers_7d.le(d.item_users_7d)
        & d.cat_buyers_7d.le(d.cat_users_7d)
        & d.pair_recency_h.le(d[CART].fillna(168))
    ).all():
        raise ValueError("Inconsistent counts or intervals")


def update(hist, d):
    for col, counts in hist.items():
        counts.update(d[col].value_counts(sort=False, dropna=True).to_dict())


def window(local: Path, t: pd.Timestamp, size: int, reference):
    """Compare every repeated user profile against its unique Step 37 record."""
    users = matrix.indexed(
        local, "user_features_7d.parquet", ["user_id"], user.FEATURES, t
    )
    if users.isna().any().any():
        raise ValueError("Missing user reference value")
    seen = np.zeros(len(users), dtype="int64")
    pairs: dict[str, Counter] = {c: Counter() for c in matrix.FEATURES}
    people: dict[str, Counter] = {c: Counter() for c in user.FEATURES}
    update(people, users)
    scan = ds.dataset(str(local / matrix.NAME), format="parquet").scanner(
        columns=matrix.IDS + matrix.FEATURES,
        filter=ds.field("cutoff") == t.to_pydatetime(),
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    )
    keys = []
    rows = 0
    for b in scan.to_batches():
        if not len(b):
            continue
        d = b.to_pandas().reset_index(drop=True)
        validate(d)
        pos = matrix.positions(d, ["user_id"], users.index)
        if not d[user.FEATURES].equals(users.take(pos).reset_index(drop=True)):
            raise ValueError("Step 37 user values mismatch")
        np.add.at(seen, pos, 1)
        keys.append(d[matrix.pair.PAIR])
        rows += len(d)
        update(pairs, d)
    if (
        rows != reference.matrix_rows
        or rows == 0
        or rows != reference.candidate_pairs
        or rows - sum(pairs[CART].values()) != reference.cart_recency_nulls
        or rows - sum(pairs[REPEAT].values()) != reference.repeat_share_nulls
        or reference.other_nulls != 0
    ):
        raise ValueError("Step 45 audit mismatch")
    if pd.concat(keys, ignore_index=True).duplicated().any():
        raise ValueError("Duplicate candidate key")
    if not np.array_equal(seen, users.user_items_7d.to_numpy()):
        raise ValueError("Step 37 user candidate counts mismatch")
    for level, hist, total in [("pair", pairs, rows), ("user", people, len(users))]:
        for feature, counts in hist.items():
            yield dict(
                cutoff=t.date(), level=level, feature=feature, **describe(counts, total)
            )


def run(
    local: Path = user.LOCAL,
    tables: Path = matrix.REPORT.parent,
    batch_size: int = 100_000,
) -> None:
    """Use A for review decisions. B contributes only descriptive statistics."""
    if batch_size < 1:
        raise ValueError("Expected positive batch size")
    ref = pd.read_csv(
        tables / matrix.REPORT.name,
        parse_dates=["cutoff"],
        usecols=[
            "cutoff",
            "matrix_rows",
            "candidate_pairs",
            "cart_recency_nulls",
            "repeat_share_nulls",
            "other_nulls",
        ],
    ).set_index("cutoff")
    dates = [pd.Timestamp(s) for s in user.CUTOFFS]
    if (
        len(dates) != 2
        or dates[0] >= dates[1]
        or not ref.index.is_unique
        or not all(t in ref.index for t in dates)
    ):
        raise ValueError("Expected distinct A and B snapshots and audit rows")
    profiles = []
    flags = []
    for i, t in enumerate(dates):
        print(f"Profiling {t.date()}...", flush=True)
        for row in window(local, t, batch_size, ref.loc[t]):
            profiles.append(row)
            if i == 0:
                reasons = screen(row)
                flags.append(
                    dict(
                        cutoff=row["cutoff"],
                        level=row["level"],
                        feature=row["feature"],
                        **reasons,
                        review=any(reasons.values()),
                    )
                )
    profile = pd.DataFrame(profiles)
    review = pd.DataFrame(flags)
    with TemporaryDirectory(dir=tables) as folder:
        for name, frame in [(PROFILE, profile), (SCREEN, review)]:
            frame.to_csv(Path(folder) / name, index=False, float_format="%.12g")
        for name in (PROFILE, SCREEN):
            (Path(folder) / name).replace(tables / name)
    print(
        profile.groupby(["cutoff", "level"])
        .agg(
            rows=("rows", "first"),
            features=("feature", "size"),
            missing_cells=("nulls", "sum"),
        )
        .to_string()
    )
    print("A | review counts by reason (can overlap)")
    print(review.groupby("level").sum(numeric_only=True).to_string())
    print(
        f"PASS | {len(profile)} profiles | {len(review)} A checks | No features dropped"
    )


if __name__ == "__main__":
    run()
