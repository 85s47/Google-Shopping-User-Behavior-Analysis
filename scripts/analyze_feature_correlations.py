"""Step 47. Pairwise-complete Pearson coefficients in training window A."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# isort: split
import build_feature_matrix as matrix
import build_user_features as user
import profile_feature_quality as quality

CUTOFF = user.CUTOFFS[0]
REPORT = "feature_correlations_7d.csv"
THRESHOLD = 0.85
SOURCES = {
    "user": ("user_features_7d.parquet", user.FEATURES),
    "pair": (matrix.NAME, matrix.FEATURES),
}


class Moments:
    """Cell (i,j) tracks feature i on the rows observed for both i and j."""

    def __init__(self, width: int):
        shape = (width, width)
        self.n = np.zeros(shape, dtype="int64")
        self.mean = np.zeros(shape)
        self.m2 = np.zeros(shape)
        self.cross = np.zeros(shape)

    def add(self, values: np.ndarray) -> None:
        """Combine centered block moments, including differences in block means."""
        if np.isinf(values).any():
            raise ValueError("Infinite input")
        valid = ~np.isnan(values)
        # Two nullable fields give at most four distinct masks per block.
        patterns, codes = np.unique(
            np.packbits(valid, axis=1), axis=0, return_inverse=True
        )
        for k, pattern in enumerate(patterns):
            cols = np.flatnonzero(np.unpackbits(pattern)[: values.shape[1]])
            if not len(cols):
                continue
            x = values[np.ix_(codes.ravel() == k, cols)]
            idx = np.ix_(cols, cols)
            old = self.n[idx]
            total = old + len(x)
            avg = x.mean(axis=0)
            same = x.min(axis=0) == x.max(axis=0)
            avg[same] = x[0, same]
            centered = x - avg
            gram = centered.T @ centered
            delta = avg[:, None] - self.mean[idx]
            factor = old * len(x) / total
            self.cross[idx] += gram + factor * delta * delta.T
            self.m2[idx] += np.diag(gram)[:, None] + factor * delta**2
            self.mean[idx] += delta * (len(x) / total)
            self.n[idx] = total

    def result(self) -> np.ndarray:
        """A constant on the overlap has no defined Pearson coefficient."""
        denom = np.sqrt(self.m2 * self.m2.T)
        r = np.full(self.n.shape, np.nan)
        np.divide(self.cross, denom, out=r, where=(self.n >= 2) & (denom > 0))
        if (np.abs(r) > 1 + 1e-9).any():
            raise ValueError("Invalid correlation")
        np.clip(r, -1, 1, out=r)
        return r


def measure(local, profile, level, size):
    filename, fields = SOURCES[level]
    data = ds.dataset(str(local / filename), format="parquet")
    batches = data.scanner(
        columns=fields,
        filter=ds.field("cutoff") == pd.Timestamp(CUTOFF).to_pydatetime(),
        batch_size=size,
        batch_readahead=2,
        use_threads=False,
    ).to_batches()
    acc = Moments(len(fields))
    rows = 0
    for batch in batches:
        if len(batch):
            acc.add(batch.to_pandas().to_numpy(dtype="float64", na_value=np.nan))
            rows += len(batch)
    check = profile.loc[profile.level.eq(level)].set_index("feature")
    if not rows or not check.index.is_unique or set(check.index) != set(fields):
        raise ValueError(f"Invalid Step 46 feature list for {level}")
    check = check.loc[fields]
    valid = acc.n.diagonal()
    if not check.rows.eq(rows).all() or not np.array_equal(valid, check.valid):
        raise ValueError(f"Step 46 count mismatch for {level}")
    present = valid > 0
    if not (
        np.allclose(
            acc.mean.diagonal()[present],
            check["mean"].to_numpy()[present],
            rtol=1e-8,
            atol=1e-12,
        )
        and np.allclose(
            acc.m2.diagonal()[present] / valid[present],
            check.variance.to_numpy()[present],
            rtol=1e-8,
            atol=1e-12,
        )
    ):
        raise ValueError(f"Step 46 moment mismatch for {level}")
    r = acc.result()
    records = []
    for i, j in combinations(range(len(fields)), 2):
        count = int(acc.n[i, j])
        value = r[i, j]
        status = "ok"
        if count < 2:
            status = "insufficient_rows"
        elif np.isnan(value):
            status = "constant_on_overlap"
        records.append(
            dict(
                cutoff=CUTOFF,
                level=level,
                feature_x=fields[i],
                feature_y=fields[j],
                pearson_r=value,
                n_valid=count,
                coverage_pct=100 * count / rows,
                status=status,
                review=bool(abs(value) >= THRESHOLD),
            )
        )
    return r, acc.n, rows, records


def run(
    local: Path = user.LOCAL,
    results: Path = user.ROOT / "results",
    batch_size: int = 100_000,
) -> None:
    """Read the two feature tables and Step 46 audit, without labels."""
    from correlation_heatmap import render

    if batch_size < 1:
        raise ValueError("Expected positive batch size")
    tables = results / "tables"
    figures = results / "figures"
    profile = pd.read_csv(tables / quality.PROFILE)
    profile = profile.loc[profile.cutoff.eq(CUTOFF)]
    records = []
    images = {}
    for level, (_, fields) in SOURCES.items():
        r, n, rows, pairs = measure(local, profile, level, batch_size)
        records.extend(pairs)
        images[f"correlation_{level}_7d.svg"] = render(
            level, fields, r, n, rows, CUTOFF, THRESHOLD
        )
        print(f"{level} | {rows:,} rows | {len(fields)} features | {len(pairs)} pairs")
    report = pd.DataFrame(records).sort_values(
        "pearson_r", key=lambda x: x.abs(), ascending=False, kind="stable"
    )
    if report.duplicated(["level", "feature_x", "feature_y"]).any():
        raise ValueError("Repeated pair")
    figures.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=tables) as td, TemporaryDirectory(dir=figures) as fd:
        out = Path(td) / REPORT
        report.to_csv(out, index=False, float_format="%.12g")
        for name, svg in images.items():
            (Path(fd) / name).write_text(svg, encoding="utf-8")
        for name in images:
            (Path(fd) / name).replace(figures / name)
        out.replace(tables / REPORT)
    high = report.loc[
        report.review, ["level", "feature_x", "feature_y", "pearson_r", "n_valid"]
    ]
    print(high.to_string(index=False))
    missing = int(report.pearson_r.isna().sum())
    print(f"PASS | {len(report)} pairs | {len(high)} for review | {missing} undefined")
    print("Window A only | No labels used | No features dropped")


if __name__ == "__main__":
    run()
