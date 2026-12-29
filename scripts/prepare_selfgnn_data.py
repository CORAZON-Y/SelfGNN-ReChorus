"""Prepare the two ReChorus sequence datasets with shared fixed candidates."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


KEYS = ["user_id", "item_id", "time"]
PHASES = ("train", "dev", "test")
AMAZON = "Grocery_and_Gourmet_Food"
MOVIELENS = "ML_1MTOPK"
NEGATIVES = 99


def movie_splits(archive):
    with ZipFile(archive) as source, source.open("ml-1m/ratings.dat") as ratings:
        normalized = ratings.read().replace(b"::", b"\t")
    all_ratings = pd.read_csv(
        BytesIO(normalized), sep="\t", names=["user_id", "item_id", "rating", "time"]
    )
    positive = all_ratings.loc[all_ratings.rating >= 4, KEYS]
    while True:
        user_counts = positive.user_id.value_counts()
        item_counts = positive.item_id.value_counts()
        filtered = positive[
            positive.user_id.map(user_counts).ge(5) & positive.item_id.map(item_counts).ge(5)
        ]
        if len(filtered) == len(positive):
            break
        positive = filtered

    # The upstream notebook uses days relative to the first retained rating.
    retained = all_ratings[
        all_ratings.user_id.isin(positive.user_id) & all_ratings.item_id.isin(positive.item_id)
    ]
    day = positive.time // 86_400 - retained.time.min() // 86_400
    first_cut = int(day.max() * 0.8)
    second_cut = int(day.max() * 0.9)
    train = positive[day <= first_cut]
    warm = positive.user_id.isin(train.user_id) & positive.item_id.isin(train.item_id)
    splits = {
        "train": train.copy(),
        "dev": positive[(day > first_cut) & (day <= second_cut) & warm].copy(),
        "test": positive[(day > second_cut) & warm].copy(),
    }
    for key in ("user_id", "item_id"):
        ids = sorted(train[key].unique(), key=str)
        mapping = {original: new for new, original in enumerate(ids, start=1)}
        for split in splits.values():
            split[key] = split[key].map(mapping)
    return splits


def write_dataset(splits, output):
    splits = {
        phase: frame[KEYS].astype("int64").sort_values(["user_id", "time", "item_id"]).copy()
        for phase, frame in splits.items()
    }
    all_rows = pd.concat(splits.values(), ignore_index=True)
    if all_rows.duplicated(KEYS).any() or (all_rows[KEYS[:2]] <= 0).any().any():
        raise ValueError(f"{output.name}: invalid or duplicate interaction keys")
    items = np.sort(all_rows.item_id.unique())
    if not np.array_equal(items, np.arange(1, items[-1] + 1)):
        raise ValueError(f"{output.name}: item IDs must be contiguous starting at 1")
    observed = all_rows.groupby("user_id").item_id.agg(set).to_dict()
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "users": len(observed),
        "items": len(items),
        "interactions": len(all_rows),
        "negative_count": NEGATIVES,
        "splits": {},
    }
    for phase, frame in splits.items():
        if phase != "train":
            random = np.random.default_rng(1 if phase == "dev" else 2)
            negatives = []
            for user in frame.user_id:
                known = observed[user]
                if len(items) - len(known) < NEGATIVES:
                    raise ValueError(f"{output.name}: fewer than 99 candidates for user {user}")
                selected = set()
                sampled = []
                while len(sampled) < NEGATIVES:
                    for candidate in random.integers(1, len(items) + 1, size=32).tolist():
                        if candidate not in known and candidate not in selected:
                            selected.add(candidate)
                            sampled.append(candidate)
                            if len(sampled) == NEGATIVES:
                                break
                negatives.append(sampled)
            frame["neg_items"] = negatives
        path = output / f"{phase}.csv"
        frame.to_csv(path, sep="\t", index=False)
        summary["splits"][phase] = {
            "rows": len(frame),
            "users": int(frame.user_id.nunique()),
            "items": int(frame.item_id.nunique()),
            "time_min": int(frame.time.min()),
            "time_max": int(frame.time.max()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return summary


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movielens-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=root / "data" / "selfgnn_prepared")
    args = parser.parse_args()
    amazon = {
        phase: pd.read_csv(root / "data" / AMAZON / f"{phase}.csv", sep="\t", usecols=KEYS)
        for phase in PHASES
    }
    stats = {
        AMAZON: write_dataset(amazon, args.output / AMAZON),
        MOVIELENS: write_dataset(movie_splits(args.movielens_zip), args.output / MOVIELENS),
    }
    serialized = json.dumps(stats, indent=2) + "\n"
    (args.output / "data_audit.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
