"""Stage 1 - Synthetic network traffic dataset generation.

Each traffic category is drawn from distributions loosely modelled on the
flow statistics found in CIC-IDS2017 (durations in microseconds, rates per
second). Rates are *derived* from packet counts, packet sizes and duration so
the features stay physically consistent with each other.

Some deliberate realism is added:
  * overlapping distributions (e.g. DoS vs DDoS, BENIGN SSH vs BruteForce),
  * a small fraction of "noisy" records,
  * a handful of duplicate rows and missing values, so the preprocessing
    stage has real work to do.

NOTE: this data is synthetic and is NOT a substitute for real captured traffic.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config


def _rates(rng, fwd, bwd, duration_us, mean_pkt_size, size_sd):
    """Derive Flow Bytes/s and Flow Packets/s from counts, sizes and duration."""
    total_pkts = fwd + bwd
    pkt_size = np.clip(rng.normal(mean_pkt_size, size_sd, len(fwd)), 40, 1500)
    total_bytes = total_pkts * pkt_size
    seconds = np.maximum(duration_us, 1) / 1e6
    return total_bytes / seconds, total_pkts / seconds


def _benign(rng, n):
    common = np.array([80, 443, 53, 22, 25, 110, 143, 8080, 3306, 123])
    ports = np.where(rng.random(n) < 0.8,
                     rng.choice(common, n, p=[.25, .35, .15, .04, .03, .03, .03, .05, .04, .03]),
                     rng.integers(1024, 65535, n))
    duration = rng.lognormal(13.0, 1.6, n)                  # ~0.4 s median, long tail
    fwd = rng.poisson(rng.lognormal(2.2, 0.9, n)) + 1
    bwd = np.maximum(0, (fwd * rng.uniform(0.6, 1.6, n)).astype(int))
    bps, pps = _rates(rng, fwd, bwd, duration, 600, 350)
    syn = rng.choice([0, 1, 2], n, p=[0.35, 0.6, 0.05])
    return ports, duration, fwd, bwd, bps, pps, syn


def _dos(rng, n):
    ports = rng.choice([80, 443, 8080], n, p=[0.7, 0.2, 0.1])
    duration = rng.lognormal(14.5, 1.5, n)                 # long-lived (Slowloris/Hulk style)
    fwd = rng.poisson(rng.lognormal(3.3, 0.8, n)) + 3
    bwd = np.maximum(0, (fwd * rng.uniform(0.0, 0.5, n)).astype(int))
    bps, pps = _rates(rng, fwd, bwd, duration, 300, 200)
    syn = rng.poisson(1.5, n) + 1
    return ports, duration, fwd, bwd, bps, pps, syn


def _ddos(rng, n):
    ports = rng.choice([80, 443], n, p=[0.85, 0.15])
    duration = rng.lognormal(10.5, 1.5, n)                 # short, many sources
    fwd = rng.poisson(rng.lognormal(1.6, 0.7, n)) + 1
    bwd = rng.poisson(0.6, n)
    bps, pps = _rates(rng, fwd, bwd, duration, 120, 80)
    syn = rng.poisson(2.5, n) + 1
    return ports, duration, fwd, bwd, bps, pps, syn


def _portscan(rng, n):
    ports = rng.integers(1, 65535, n)
    duration = rng.lognormal(4.5, 1.4, n)                  # microseconds - very short
    fwd = rng.choice([1, 1, 1, 2, 2, 3], n)
    bwd = rng.choice([0, 1, 1, 1], n)
    bps, pps = _rates(rng, fwd, bwd, duration, 55, 10)
    syn = rng.choice([1, 1, 1, 2], n)
    return ports, duration, fwd, bwd, bps, pps, syn


def _bruteforce(rng, n):
    ports = rng.choice([22, 21, 3389, 23], n, p=[0.6, 0.3, 0.07, 0.03])
    duration = rng.lognormal(15.0, 0.9, n)                 # several seconds per attempt
    fwd = rng.poisson(rng.lognormal(2.8, 0.4, n)) + 4
    bwd = np.maximum(1, (fwd * rng.uniform(0.7, 1.3, n)).astype(int))
    bps, pps = _rates(rng, fwd, bwd, duration, 110, 60)
    syn = rng.choice([1, 2], n, p=[0.85, 0.15])
    return ports, duration, fwd, bwd, bps, pps, syn


GENERATORS = {
    "BENIGN": _benign,
    "DoS": _dos,
    "DDoS": _ddos,
    "PortScan": _portscan,
    "BruteForce": _bruteforce,
}


def generate_dataset(records_per_class: int = config.RECORDS_PER_CLASS,
                     seed: int = config.RANDOM_STATE,
                     noise_fraction: float = 0.03,
                     n_duplicates: int = 25,
                     n_missing: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for label in config.CLASSES:
        cols = GENERATORS[label](rng, records_per_class)
        df = pd.DataFrame(dict(zip(config.FEATURES, cols)))
        df[config.LABEL_COLUMN] = label
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data[config.FEATURES] = data[config.FEATURES].astype("float64")

    # Label-preserving noise: perturb a few records strongly so classes overlap.
    noisy = rng.random(len(data)) < noise_fraction
    for col in config.SKEWED_FEATURES:
        data.loc[noisy, col] = data.loc[noisy, col] * rng.lognormal(0, 1.2, noisy.sum())

    # Integer / rounding conventions similar to CIC-IDS flow exports.
    int_cols = ["Destination Port", "Flow Duration", "Total Fwd Packets",
                "Total Backward Packets", "SYN Flag Count"]
    data[int_cols] = data[int_cols].round().astype("int64")
    data["Flow Bytes/s"] = data["Flow Bytes/s"].round(3)
    data["Flow Packets/s"] = data["Flow Packets/s"].round(3)

    # Data-quality issues for the preprocessing stage to clean up.
    miss_rows = rng.choice(len(data), n_missing, replace=False)
    miss_cols = rng.choice(config.SKEWED_FEATURES, n_missing)
    for r, c in zip(miss_rows, miss_cols):
        data.at[r, c] = np.nan
    dup_idx = rng.choice(len(data), n_duplicates, replace=False)
    data = pd.concat([data, data.iloc[dup_idx]], ignore_index=True)

    return data.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic network traffic dataset")
    parser.add_argument("--records-per-class", type=int, default=config.RECORDS_PER_CLASS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    config.ensure_dirs()
    df = generate_dataset(args.records_per_class, args.seed)
    df.to_csv(config.DATASET_PATH, index=False)
    print(f"[dataset] wrote {len(df):,} rows -> {config.DATASET_PATH.relative_to(config.ROOT_DIR)}")
    print(df[config.LABEL_COLUMN].value_counts().to_string())


if __name__ == "__main__":
    main()
