"""Create nested 5%, 10%, and 20% graph-only noise on prepared Amazon data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_selfgnn_data import AMAZON, KEYS


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data" / "selfgnn_prepared" / AMAZON)
    parser.add_argument("--output", type=Path, default=root / "data" / "selfgnn_prepared" / "noise")
    args = parser.parse_args()
    train = pd.read_csv(args.dataset / "train.csv", sep="\t", usecols=KEYS)
    heldout = [
        pd.read_csv(args.dataset / f"{phase}.csv", sep="\t", usecols=["user_id", "item_id"])
        for phase in ("dev", "test")
    ]
    positives = pd.concat([train[["user_id", "item_id"]], *heldout])
    forbidden = set(positives.itertuples(index=False, name=None))
    start, end = int(train.time.min()), int(train.time.max())
    windows = ((train.time - start) * 3 // (end - start)).clip(upper=2)
    users = np.unique(train.user_id)
    items = np.unique(train.item_id)
    random = np.random.default_rng(4601)
    args.output.mkdir(parents=True, exist_ok=True)
    batches = {fraction: [] for fraction in (5, 10, 20)}
    original_edges = 0
    for window in range(3):
        interaction = train.loc[windows.eq(window)]
        edges = len(interaction[["user_id", "item_id"]].drop_duplicates())
        original_edges += edges
        maximum = round(edges * 0.20)
        sampled = []
        times = interaction.time.to_numpy()
        while len(sampled) < maximum:
            user = int(random.choice(users))
            item = int(random.choice(items))
            if (user, item) not in forbidden:
                forbidden.add((user, item))
                sampled.append((user, item, int(random.choice(times))))
        for fraction in batches:
            batches[fraction].extend(sampled[:round(edges * fraction / 100)])
    manifest = {}
    for fraction, rows in batches.items():
        path = args.output / f"noise_{fraction:02d}.tsv"
        pd.DataFrame(rows, columns=KEYS).to_csv(path, sep="\t", index=False)
        manifest[str(fraction)] = {
            "graph_edges_added": len(rows),
            "original_graph_edges": original_edges,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (args.output / "noise_audit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
