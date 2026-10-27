"""Explicit commands: inspect, freeze a cohort, train one fold, or evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bmd_regression.config import load_config, save_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plain 3D CNN BMD regression baselines")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config", help="Validate YAML without training or writing files")
    check.add_argument("--config", required=True)
    audit = commands.add_parser("audit", help="Read source files and report eligibility; no training")
    audit.add_argument("--config", required=True)
    audit.add_argument("--output", type=Path, help="Optionally write the full audit JSON")
    prepare = commands.add_parser("prepare", help="Explicitly freeze an eligible cohort and patient splits")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--output", type=Path, help="New preparation directory; existing paths are rejected")
    train = commands.add_parser("train", help="Train exactly one fold using a frozen cohort")
    train.add_argument("--config", required=True)
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--splits", type=Path, required=True)
    train.add_argument("--fold", type=int, default=0)
    train.add_argument("--run-name")
    train.add_argument("--resume", type=Path, help="Resume this project's checkpoints/last.pt")
    evaluate = commands.add_parser("evaluate", help="Evaluate on the original train/validation fold")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--splits", type=Path, required=True)
    evaluate.add_argument("--fold", type=int, default=0)
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="val")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "evaluate":
        from bmd_regression.training.engine import evaluate_checkpoint
        result = evaluate_checkpoint(args.checkpoint, args.manifest, args.splits, args.split, args.fold)
        print(result)
        return
    config = load_config(args.config)
    if args.command == "check-config":
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    if args.command == "train":
        from bmd_regression.training.engine import fit
        print(fit(config, args.manifest, args.splits, args.fold, args.run_name, args.resume))
        return
    from bmd_regression.data.inventory import build_manifest
    from bmd_regression.utils.artifacts import preparation_record, timestamp, write_json
    manifest, audit = build_manifest(config)
    if args.command == "audit":
        print(json.dumps(audit["summary"], ensure_ascii=False, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.exists():
                raise FileExistsError(f"Audit output already exists: {args.output}")
            write_json(args.output, audit)
        return
    from bmd_regression.data.splits import create_splits
    splits = create_splits(manifest, config)
    destination = args.output or (
        Path(config["output"]["root"]) / "prepared" / f"{config['experiment']['name']}_{timestamp()}"
    )
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    manifest.to_csv(destination / "manifest.csv", index=False)
    splits.to_csv(destination / "splits.csv", index=False)
    write_json(destination / "audit.json", audit)
    save_config(config, destination / "config.resolved.yaml")
    write_json(destination / "preparation.json", preparation_record(
        config, destination / "manifest.csv", destination / "splits.csv"
    ))
    print(json.dumps({
        "directory": str(destination), "patients": len(manifest),
        "manifest": str(destination / "manifest.csv"), "splits": str(destination / "splits.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
