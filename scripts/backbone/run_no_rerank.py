"""Launch an existing train/test entry point with a fail-closed reranking guard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import types
from datetime import datetime, timezone


def forbidden_reranking(*args, **kwargs):
    raise RuntimeError("Reranking is forbidden in this run; use direct feature distances.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--mode", choices=("train", "test"), required=True)
    parser.add_argument("--development-validation", action="store_true")
    parser.add_argument("--normalized-triplet", action="store_true")
    parser.add_argument("--full-training-metric", action="store_true")
    parser.add_argument("--supervised-contrastive", action="store_true")
    parser.add_argument("--supervised-contrastive-light", action="store_true")
    parser.add_argument("--synchronized-geometry", action="store_true")
    parser.add_argument("--cross-batch-negatives", action="store_true")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="New, non-existing run directory")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    config = Path(args.config).resolve()
    output = Path(args.output).resolve()
    entry_dir = repo / "scripts/backbone" if (repo / "scripts/backbone/train.py").is_file() else repo
    entry = entry_dir / (args.mode + ".py")
    if args.development_validation:
        if args.mode != "train":
            parser.error("Development validation is only for training")
        entry = repo / "train_raw_validation.py"
    if args.normalized_triplet:
        if not args.development_validation:
            parser.error("Normalized-triplet experiment requires development validation")
        entry = repo / "train_raw_metric.py"
    if args.full_training_metric:
        if args.mode != "train" or args.development_validation or args.normalized_triplet:
            parser.error("Full training metric is a separate train-only entry")
        entry = repo / "train_raw_metric_full.py"
    if args.supervised_contrastive:
        if not args.full_training_metric:
            parser.error("Supervised contrastive pilot requires full-training-metric")
        entry = repo / "train_raw_supcon_full.py"
    if args.supervised_contrastive_light:
        if not args.full_training_metric or args.supervised_contrastive:
            parser.error("Light supervised contrastive pilot requires full-training-metric")
        entry = repo / "train_raw_supcon_light.py"
    if args.synchronized_geometry:
        if not args.full_training_metric or args.supervised_contrastive:
            parser.error("Synchronized geometry is an isolated full-training-metric pilot")
        entry = repo / "train_raw_sync_full.py"
    if args.cross_batch_negatives:
        if not args.full_training_metric or args.supervised_contrastive or args.synchronized_geometry:
            parser.error("Cross-batch negatives is an isolated full-training-metric pilot")
        entry = repo / "train_raw_memory_full.py"
    if not entry.is_file() or not config.is_file():
        parser.error("Repository entry point or configuration does not exist")
    opts = args.opts[1:] if args.opts[:1] == ["--"] else args.opts
    if len(opts) % 2:
        parser.error("Overrides must be KEY VALUE pairs")
    for key, value in zip(opts[::2], opts[1::2]):
        if "RERANK" in key.upper().replace("_", ""):
            if value.lower() not in ("no", "false", "0"):
                parser.error("Cannot enable reranking")
        if key == "OUTPUT_DIR":
            parser.error("Use --output instead of overriding OUTPUT_DIR")
    output.mkdir(parents=True, exist_ok=False)
    # Install before importing processor/metrics: even legacy direct imports fail.
    guard = types.ModuleType("utils.reranking")
    guard.re_ranking = forbidden_reranking
    sys.modules["utils.reranking"] = guard
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    sys.argv = [str(entry), "--config_file", str(config), *opts,
                "TEST.RE_RANKING", "no", "OUTPUT_DIR", str(output)]
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "reranking": False, "guarded_module": "utils.reranking",
        "mode": args.mode, "repo": str(repo), "entry": str(entry),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "entry_sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
        "argv": sys.argv, "status": "running",
        "note": "No claim about TPA/TTA; inspect resolved configuration separately.",
    }
    manifest_path = output / "no_rerank_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[PROTOCOL] reranking=FORBIDDEN; output=" + str(output), flush=True)
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
