"""Run or resume a fixed ReChorus experiment matrix and summarize its logs."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "selfgnn_rerun"
DATASETS = ("Grocery_and_Gourmet_Food", "ML_1MTOPK")
MODELS = ("GRU4Rec", "SASRec", "SelfGNN", "SelfGNN-noSAL")
METRICS = ("HR@10", "NDCG@10", "HR@20", "NDCG@20")
METRIC_PATTERN = r"(HR@10|NDCG@10|HR@20|NDCG@20):([0-9.]+)"


def model_args(model):
    if model == "GRU4Rec":
        return ["--hidden_size", "64", "--lr", "0.001", "--l2", "0.0001"]
    if model == "SASRec":
        return ["--num_layers", "1", "--num_heads", "2", "--lr", "0.001", "--l2", "0.000001"]
    return [
        "--num_windows", "3", "--gnn_layers", "1", "--num_heads", "2", "--attn_layers", "1",
        "--edge_dropout", "0.2", "--sal_hidden_size", "32", "--sal_pairs", "32",
        "--sal_weight", "0" if model.endswith("-noSAL") else "0.1", "--lr", "0.001", "--l2", "0.000001",
    ]


def command(args, dataset, model, seed, folder):
    invocation = [
        sys.executable, "main.py", "--model_name", model.removesuffix("-noSAL"),
        "--path", str(args.data), "--dataset", dataset,
        "--gpu", "", "--random_seed", str(seed),
        "--emb_size", str(args.emb_size), "--history_max", "20",
        "--batch_size", str(args.batch_size), "--eval_batch_size", "128",
        "--epoch", str(args.epochs), "--early_stop", "0", "--optimizer", "Adam",
        "--num_workers", "0", "--buffer", "0", "--num_neg", "1", "--test_all", "0",
        "--topk", "10,20", "--metric", "NDCG,HR", "--main_metric", "NDCG@10",
        "--test_epoch", "-1", "--save_final_results", "0",
        "--log_file", str(folder / "train.log"), "--model_path", str(folder / "best.pt"),
        *model_args(model),
    ]
    if args.regenerate:
        invocation.extend(["--regenerate", "1"])
    if args.noise_graph is not None:
        invocation.extend(["--graph_noise_path", str(args.noise_graph)])
    return invocation


def extract_run(folder, dataset, model, seed, seconds):
    log = (folder / "train.log").read_text(encoding="utf-8")
    test = re.search(r"Test After Training:\s*\((.+)\)", log)[1]
    dev = re.search(r"Dev  After Training:\s*\((.+)\)", log)[1]
    best = re.search(r"Best Iter\(dev\)=\s*(\d+)", log)[1]
    parameters = re.search(r"#params:\s*(\d+)", log)[1]
    row = {
        "dataset": dataset, "model": model, "seed": seed, "best_epoch": int(best),
        "parameters": int(parameters), "wall_seconds": round(seconds, 2),
    }
    row.update({key: float(value) for key, value in re.findall(METRIC_PATTERN, test)})
    row.update({f"dev_{key}": float(value) for key, value in re.findall(METRIC_PATTERN, dev)})
    if any(key not in row for key in METRICS):
        raise ValueError(f"Missing metrics in {folder / 'train.log'}")
    return row


def run_one(args, dataset, model, seed):
    folder = args.output / "runs" / dataset / model / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    invocation = command(args, dataset, model, seed, folder)
    metadata = {"command": invocation, "threads": args.threads}
    config = folder / "config.json"
    result = folder / "result.json"
    if config.exists() and json.loads(config.read_text()) != metadata:
        raise ValueError(f"{folder} already holds a different configuration; choose a new --output")
    if result.exists() and (folder / "best.pt").is_file():
        print(f"Reusing {dataset} / {model} / {seed}", flush=True)
        return
    config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    if args.threads is not None:
        env.update({"OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)})
    print(f"Running {dataset} / {model} / {seed}", flush=True)
    started = monotonic()
    (folder / "train.log").write_text("", encoding="utf-8")
    with (folder / "console.log").open("w", encoding="utf-8") as console:
        subprocess.run(invocation, cwd=ROOT / "src", env=env, stdout=console, stderr=subprocess.STDOUT, check=True)
    row = extract_run(folder, dataset, model, seed, monotonic() - started)
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result)
    print(f"Finished {dataset} / {model} / {seed} in {row['wall_seconds']} s, test NDCG@10={row['NDCG@10']}", flush=True)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(output):
    rows = [json.loads(path.read_text()) for path in sorted((output / "runs").glob("*/*/*/result.json"))]
    if not rows:
        return
    fields = ["dataset", "model", "seed", "best_epoch", "parameters", "wall_seconds", *METRICS]
    write_csv(output / "runs.csv", rows, fields + [f"dev_{key}" for key in METRICS])
    summary_rows = []
    ablation_rows = []
    for dataset in DATASETS:
        for model in MODELS:
            group = [row for row in rows if row["dataset"] == dataset and row["model"] == model]
            if not group:
                continue
            summary = {"dataset": dataset, "model": model, "n": len(group)}
            for key in (*METRICS, "wall_seconds"):
                values = [row[key] for row in group]
                summary[f"{key}_mean"] = round(statistics.mean(values), 6)
                summary[f"{key}_sd"] = round(statistics.stdev(values), 6) if len(values) > 1 else ""
            summary_rows.append(summary)
        with_sal = {row["seed"]: row for row in rows if row["dataset"] == dataset and row["model"] == "SelfGNN"}
        without_sal = {row["seed"]: row for row in rows if row["dataset"] == dataset and row["model"] == "SelfGNN-noSAL"}
        for seed in sorted(with_sal.keys() & without_sal.keys()):
            delta = {key: round(with_sal[seed][key] - without_sal[seed][key], 6) for key in METRICS}
            ablation_rows.append({"dataset": dataset, "seed": seed, **delta})
    write_csv(output / "summary.csv", summary_rows, list(summary_rows[0]))
    if ablation_rows:
        write_csv(output / "ablation_paired.csv", ablation_rows, ["dataset", "seed", *METRICS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "selfgnn_prepared")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2026])
    parser.add_argument("--threads", type=int, help="Set the training process's CPU thread limit.")
    parser.add_argument("--regenerate", action="store_true", help="Rebuild the dataset reader caches.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--emb-size", type=int, default=32)
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--noise-graph", type=Path, help="Additional graph-only interactions for this run.")
    noise.add_argument("--noise-sweep", type=Path, help="Directory containing the three prepared noise TSVs.")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    if args.noise_graph is not None or args.noise_sweep is not None:
        if len(args.datasets) != 1 or any(not model.startswith("SelfGNN") for model in args.models):
            parser.error("Graph-noise experiments need exactly one dataset and only SelfGNN variants.")
    if args.noise_graph is not None:
        args.noise_graph = args.noise_graph.resolve(strict=True)
    if args.summarize_only:
        summarize(args.output)
        return
    if args.noise_sweep is not None:
        output = args.output
        for label in ("05", "10", "20"):
            args.noise_graph = (args.noise_sweep / f"noise_{label}.tsv").resolve(strict=True)
            args.output = output / label
            run_matrix(args)
        return
    run_matrix(args)


def run_matrix(args):
    for seed in args.seeds:
        for dataset in args.datasets:
            for model in args.models:
                run_one(args, dataset, model, seed)
                summarize(args.output)


if __name__ == "__main__":
    main()
