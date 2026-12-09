"""One command from raw Mission 1 files to the baseline score table.

Usage:
    python -m pipeline.stage1 --data-dir data
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from eval.contract import check_scores, write_scores
from eval.scoring import labels_for_scoring, score_modes, scorer_sanity_checks, summarize_events
from models.global_std import fit_means_stds, predict
from pipeline.download import default_zip_path, download_mission1_zip, verify_mission1_zip
from pipeline.labels import load_anomaly_types, load_labels, merge_annotations
from pipeline.load import read_series, series_path
from pipeline.mission import MISSION1, PUBLISHED_LIGHTWEIGHT_F05
from pipeline.preprocess import grid_from_frames, other_series_spans, prepare_channel, stack_aligned
from pipeline.splits import validation_mask


CACHE_VERSION = 1


def find_mission_dir(root: Path) -> Path | None:
    if (root / "labels.csv").is_file() and (root / "channels").is_dir():
        return root
    if not root.exists():
        return None
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        found = find_mission_dir(child)
        if found is not None and child.name.startswith("ESA-Mission1"):
            return found
    return None


def ensure_mission_dir(data_dir: Path, download: bool) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = default_zip_path(data_dir)
    if archive.exists() and archive.stat().st_size == 3776246073:
        verify_mission1_zip(archive)
    mission = find_mission_dir(data_dir)
    if mission is not None:
        return mission
    if not archive.exists() or archive.stat().st_size < 3776246073:
        if not download:
            raise FileNotFoundError(f"No Mission 1 files under {data_dir} and download is off")
        print(f"downloading {archive}", flush=True)
        download_mission1_zip(archive)
    verify_mission1_zip(archive)
    print(f"unzipping {archive} into {data_dir}", flush=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(data_dir)
    mission = find_mission_dir(data_dir)
    if mission is None:
        raise FileNotFoundError(f"Unzipped {archive} but found no labels.csv")
    return mission


def load_prepared(mission_dir: Path, cache_path: Path, use_cache: bool, full_grid: bool) -> tuple[dict, pd.DataFrame]:
    if use_cache and cache_path.exists():
        print(f"loading {cache_path}", flush=True)
        return _read_cache(cache_path), merge_annotations(load_labels(mission_dir), load_anomaly_types(mission_dir))

    mission = MISSION1
    channels = list(mission.lightweight_channels)
    labels = merge_annotations(load_labels(mission_dir), load_anomaly_types(mission_dir))
    per_channel = {}
    for channel in channels:
        print(f"resampling {channel}", flush=True)
        raw = read_series(series_path(mission_dir, "channels", channel))
        for part in ("train", "test"):
            per_channel[(channel, part)] = prepare_channel(raw, channel, labels, mission, part)
        del raw

    extra = {"train": [], "test": []}
    if full_grid:
        print("scanning other channels and telecommands for the shared time grid", flush=True)
        extra = other_series_spans(mission_dir, mission, skip=set(channels))
    for part in ("train", "test"):
        subset_grid = grid_from_frames([per_channel[(channel, part)] for channel in channels], mission.resampling)
        print(
            f"{part} subset grid {subset_grid[0]} .. {subset_grid[-1]} ({len(subset_grid)} rows)",
            flush=True,
        )
        if extra[part]:
            print(f"{part} extra series spans: {len(extra[part])}", flush=True)

    prepared = stack_aligned(channels, per_channel, extra, mission.resampling)
    for part in ("train", "test"):
        index = prepared[part]["index"]
        print(
            f"{part} shared grid {index[0]} .. {index[-1]} ({len(index)} rows, {len(channels)} channels)",
            flush=True,
        )
    _write_cache(cache_path, prepared)
    return prepared, labels


def run_baselines(prepared: dict, labels: pd.DataFrame, score_path: Path) -> dict:
    train = prepared["train"]
    test = prepared["test"]
    means, stds = fit_means_stds(train["values"], train["labels"])
    print("Global STD means " + ", ".join(f"{float(value):.6g}" for value in means), flush=True)
    print("Global STD stds " + ", ".join(f"{float(value):.6g}" for value in stds), flush=True)

    val = validation_mask(train["index"], MISSION1.validation_start, MISSION1.test_split)
    print(
        f"train rows {len(train['index'])} validation rows {int(val.sum())} "
        f"validation starts {MISSION1.validation_start} test starts after {MISSION1.test_split}",
        flush=True,
    )

    scores = {}
    for tol, name in ((5.0, "Global STD5"), (3.0, "Global STD3")):
        predicted = predict(test["values"], means, stds, tol)
        check_scores(predicted, len(test["index"]), len(test["channels"]))
        scores[name] = predicted
        print(f"{name} alarms {int(predicted.sum())} of {predicted.size}", flush=True)

    write_scores(score_path, scores["Global STD5"])
    print(f"wrote {score_path} shape {scores['Global STD5'].shape} dtype uint8", flush=True)

    table = labels_for_scoring(labels, test["index"], test["channels"])
    measured = {}
    details = {}
    for name, predicted in scores.items():
        print(f"scoring {name}", flush=True)
        modes = score_modes(table, test["index"], predicted)
        event_summary = summarize_events(table, test["index"], predicted)
        details[name] = {"modes": modes, "events": event_summary}
        for mode, scored in modes.items():
            measured[(name, mode)] = float(scored["EW_F_0.50"])
            print(
                f"{name} {mode} EW_F_0.50={scored['EW_F_0.50']} "
                f"EW_precision={scored['EW_precision']} EW_recall={scored['EW_recall']} "
                f"alarming_precision={scored['alarming_precision']}",
                flush=True,
            )
        print(
            f"{name} rare nominal alarms {event_summary['rare_nominal_with_alarm']} "
            f"of {event_summary['rare_nominal_total']}",
            flush=True,
        )
    counts = details["Global STD5"]["events"]
    print(
        f"lightweight test events anomalies={counts['anomalies']} rare_nominal={counts['rare_nominal']}",
        flush=True,
    )
    return {"measured": measured, "details": details, "channels": test["channels"]}


def format_results_table(measured: dict) -> str:
    lines = ["baseline,mode,published,ours"]
    for name, mode, published, _numeric in PUBLISHED_LIGHTWEIGHT_F05:
        ours = measured.get((name, mode))
        ours_text = "not run" if ours is None else f"{ours:.10f}"
        lines.append(f"{name},{mode},{published},{ours_text}")
    return "\n".join(lines)


def format_sanity(sanity: dict) -> str:
    lines = ["sanity,status,EW_F_0.50"]
    for name in ("all_zeros", "all_ones", "exact_copy"):
        row = sanity[name]
        if row["status"] == "scored":
            lines.append(f"{name},scored,{row['EW_F_0.50']}")
        else:
            lines.append(f"{name},error,{row['error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Mission 1 lightweight Global STD baselines.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    mission_dir = ensure_mission_dir(args.data_dir, download=args.download)
    print(f"mission dir {mission_dir}", flush=True)
    cache_path = args.data_dir / "derived" / f"mission1_lightweight_v{CACHE_VERSION}.npz"
    score_path = args.data_dir / "derived" / "mission1_lightweight_std5_scores.csv"
    prepared, labels = load_prepared(mission_dir, cache_path, args.use_cache, args.full_grid)

    sanity = scorer_sanity_checks()
    sanity_text = format_sanity(sanity)
    print(sanity_text, flush=True)

    outcome = run_baselines(prepared, labels, score_path)
    table = format_results_table(outcome["measured"])
    print(table, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / "stage1_baselines.csv"
    table_path.write_text(table + "\n")
    (args.output_dir / "stage1_sanity.csv").write_text(sanity_text + "\n")
    print(f"wrote {table_path}", flush=True)

    got = outcome["measured"].get(("Global STD5", "combined"))
    print(f"GATE Global STD5 combined got {got} published 0.253", flush=True)
    return 0


def _write_cache(path: Path, prepared: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    train = prepared["train"]
    test = prepared["test"]
    np.savez_compressed(
        path,
        version=np.array([CACHE_VERSION]),
        channels=np.array(train["channels"]),
        train_index=train["index"].asi8,
        test_index=test["index"].asi8,
        train_values=train["values"],
        train_labels=train["labels"],
        test_values=test["values"],
        test_labels=test["labels"],
    )
    print(f"cached {path}", flush=True)


def _read_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as blob:
        if int(blob["version"][0]) != CACHE_VERSION:
            raise ValueError(f"cache version {int(blob['version'][0])} != {CACHE_VERSION}")
        channels = [str(name) for name in blob["channels"].tolist()]
        prepared = {}
        for part in ("train", "test"):
            prepared[part] = {
                "index": pd.DatetimeIndex(blob[f"{part}_index"]),
                "values": blob[f"{part}_values"],
                "labels": blob[f"{part}_labels"],
                "channels": channels,
            }
        return prepared


if __name__ == "__main__":
    raise SystemExit(main())
