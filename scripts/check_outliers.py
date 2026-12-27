"""Compare user activity outliers before and after hourly key consolidation.

Run alongside check_duplicates.py from the project root:
    python scripts/check_outliers.py
Only the summary is written by default. Pass --save-users for a local review file.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# isort: split
from check_duplicates import CHUNK_SIZE, KEY, _partition


def _summarize_partition(path: Path) -> pd.DataFrame:
    """Keep every event's multiplicity while counting each distinct key once."""
    data = pd.read_parquet(path, columns=KEY)
    counts = data.groupby(KEY, sort=False).size().rename("behavior_count")
    return counts.groupby(level="user_id", sort=False).agg(
        raw_events="sum", unique_events="size"
    )


def user_activity(source: Path, chunk_size: int = CHUNK_SIZE) -> pd.DataFrame:
    """Calculate raw and distinct event counts for each observed user.

    Args:
        source: Original CSV with the five validated behavior fields.
        chunk_size: CSV rows per read. The same user can occur in many chunks.

    Returns:
        One row per user. The distinct count uses the key in check_duplicates.py.

    Raises:
        RuntimeError: The input and per-user counts do not reconcile.
    """
    with TemporaryDirectory(prefix="shopping_outliers_") as tmp:
        folder = Path(tmp)
        totals = _partition(source, folder, chunk_size)
        with ThreadPoolExecutor(max_workers=2) as pool:
            users = pd.concat(pool.map(_summarize_partition, sorted(folder.iterdir())))
    if not users.index.is_unique or users["raw_events"].sum() != totals["rows"]:
        raise RuntimeError("User totals do not match the source.")
    if (users["unique_events"] > users["raw_events"]).any():
        raise RuntimeError("Unique counts exceed raw counts.")
    users["excess_events"] = users["raw_events"] - users["unique_events"]
    return users.sort_index()


def flag_activity(users: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply two-sided IQR and population three-sigma rules to both counts.

    Args:
        users: Output of user_activity, indexed by user_id.

    Returns:
        Aggregate statistics and a copy of the input with Boolean flags.
        Thresholds are applied at full precision. Values on a fence are retained.
    """
    review = users.copy()
    rows = []
    for metric in ("raw_events", "unique_events"):
        x = users[metric]
        q1, median, q3 = x.quantile([0.25, 0.50, 0.75], interpolation="linear")
        iqr = q3 - q1
        mean = x.mean()
        sigma = x.std(ddof=0)
        rules = {
            "iqr": (q1 - 1.5 * iqr, q3 + 1.5 * iqr),
            "sigma3": (mean - 3 * sigma, mean + 3 * sigma),
        }
        for method, (lower, upper) in rules.items():
            low, high = x < lower, x > upper
            flag = low | high
            review[f"{metric}_{method}"] = flag
            rows.append(
                {
                    "metric": metric,
                    "method": method,
                    "users": len(x),
                    "events": int(x.sum()),
                    "q1": q1,
                    "median": median,
                    "q3": q3,
                    "iqr": iqr,
                    "mean": mean,
                    "population_std": sigma,
                    "lower": lower,
                    "upper": upper,
                    "low_users": int(low.sum()),
                    "high_users": int(high.sum()),
                    "flagged": int(flag.sum()),
                    "pct": round(float(flag.mean() * 100), 6),
                }
            )
    return pd.DataFrame(rows), review


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit activity, without dropping rows."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--save-users", action="store_true")
    args = parser.parse_args()
    source = args.root / "data" / "raw" / "user_behavior.csv"
    if not source.is_file():
        parser.error("Run from the project root or supply --root PROJECT_PATH.")
    users = user_activity(source)
    summary, review = flag_activity(users)
    print(f"Users: {len(users):,}")
    for col in users:
        print(f"{col}: {users[col].sum():,}")
    cols = ["metric", "method", "lower", "upper", "low_users", "high_users", "pct"]
    print(summary[cols].round(4).to_string(index=False))
    for method in ("iqr", "sigma3"):
        raw = review[f"raw_events_{method}"]
        unique = review[f"unique_events_{method}"]
        selected = summary["method"] == method
        summary.loc[selected, "raw_only"] = int((raw & ~unique).sum())
        summary.loc[selected, "both"] = int((raw & unique).sum())
        summary.loc[selected, "unique_only"] = int((unique & ~raw).sum())
        print(
            f"{method}: raw only {int((raw & ~unique).sum()):,}, "
            f"both {int((raw & unique).sum()):,}, "
            f"unique only {int((unique & ~raw).sum()):,}"
        )
    target = args.root / "results" / "tables" / "outlier_summary.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    summary.astype({"raw_only": int, "both": int, "unique_only": int}).to_csv(
        target, index=False
    )
    print(f"Saved {target}")
    if args.save_users:
        local = args.root / "data" / "interim" / "user_activity_flags.parquet"
        local.parent.mkdir(parents=True, exist_ok=True)
        review.reset_index().to_parquet(local, index=False)
        print(f"Saved {local}")
    print("No source records were removed or modified.")


if __name__ == "__main__":
    _main()
