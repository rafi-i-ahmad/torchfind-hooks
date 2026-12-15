"""Command line: python -m hooks <command> [options]"""
from __future__ import annotations

import argparse
import json

from . import config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="hooks", description="Generate search hooks for Torchfind with the Anthropic Batch API.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sources", help="download library sources into vendor/ (only if the libraries are not installed)")
    p.add_argument("--torch-version", default=None)
    p.add_argument("--skip-torch", action="store_true")

    p = sub.add_parser("docs", help="write data/docs.json: a docstring excerpt per inventory symbol")
    p.add_argument("--no-import", action="store_true", help="read sources only, never import a library")

    sub.add_parser("inputs", help="write data/inputs/*.json: entries grouped into shards")

    p = sub.add_parser("estimate", help="rough token and cost estimate for a full run")
    p.add_argument("--models", nargs="+", default=list(config.MODELS))
    p.add_argument("--merger", default=None)
    p.add_argument("--thinking-factor", type=float, default=1.0)

    def run_args(p, models=False):
        p.add_argument("--run", required=True, help="run name (a folder under runs/)")
        p.add_argument("--only", nargs="*", default=None, help="shard ids or prefixes, e.g. torch-core")
        if models:
            p.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))

    p = sub.add_parser("smoke", help="one shard on one model, synchronously, to check the prompt (full price)")
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="sonnet", choices=list(config.MODELS))
    p.add_argument("--shard", required=True)

    p = sub.add_parser("submit-gen", help="submit the generation batch (every shard x every model)")
    run_args(p, models=True)
    p.add_argument("--dry-run", action="store_true", help="write the requests to a JSONL file instead of submitting")
    p.add_argument("--missing-only", action="store_true", help="only shards without a saved output")

    p = sub.add_parser("status", help="show batch progress")
    p.add_argument("--run", required=True)
    p.add_argument("--wait", action="store_true", help="poll every minute until all batches have ended")

    p = sub.add_parser("collect-gen", help="download and check generation results")
    p.add_argument("--run", required=True)

    p = sub.add_parser("submit-merge", help="submit the merge batch (one request per shard)")
    run_args(p)
    p.add_argument("--merger", default=None, help=f"model id (default {config.MERGER})")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--missing-only", action="store_true")
    p.add_argument("--min-writers", type=int, default=2)

    p = sub.add_parser("collect-merge", help="download and check merge results")
    p.add_argument("--run", required=True)

    p = sub.add_parser("stats", help="per-model contribution to the merged set")
    p.add_argument("--run", required=True)

    p = sub.add_parser("leaks", help="list merged hooks that may contain the symbol's own name")
    p.add_argument("--run", required=True)

    p = sub.add_parser("roundtrip", help="embedding filter: drop hooks that do not find their own entry")
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="hotchpotch/bekko-embedding-v1-a25m")
    p.add_argument("--top-k", type=int, default=3)

    p = sub.add_parser("dupes", help="duplicate check: drop hooks shared by unrelated entries, report ties between twins")
    p.add_argument("--run", required=True)
    p.add_argument("--drop-twins", action="store_true", help="also drop hooks shared by the same operation in two libraries or classes")
    p.add_argument("--near", default=None, metavar="MODEL", help="embedding model: also list near-duplicate pairs (report only)")
    p.add_argument("--threshold", type=float, default=0.95, help="cosine cut-off for --near")

    p = sub.add_parser("export", help="write out/hooks.json and out/section_priors.json")
    p.add_argument("--run", required=True)
    p.add_argument("--source", default="auto", choices=["auto", "merged", "deduped", "filtered"],
                   help="which set to export; auto takes filtered/ or deduped/ if exactly one exists, else merged/")
    p.add_argument("--unfiltered", action="store_true", help="same as --source merged")

    a = ap.parse_args(argv)
    if a.cmd == "sources":
        from . import sources
        sources.main(a.torch_version, a.skip_torch)
    elif a.cmd == "docs":
        from . import docs
        docs.main(use_import=not a.no_import)
    elif a.cmd == "inputs":
        from . import inputs
        inputs.main()
    elif a.cmd == "estimate":
        from . import report
        report.print_estimate(a.models, a.merger, a.thinking_factor)
    else:
        from . import batch, report
        if a.cmd == "smoke":
            batch.smoke(a.run, a.model, a.shard)
        elif a.cmd == "submit-gen":
            batch.submit_gen(a.run, a.models, a.only, a.dry_run, a.missing_only)
        elif a.cmd == "status":
            batch.wait(a.run) if a.wait else batch.status(a.run)
        elif a.cmd == "collect-gen":
            batch.collect_gen(a.run)
        elif a.cmd == "submit-merge":
            batch.submit_merge(a.run, a.merger, a.only, a.dry_run, a.min_writers, a.missing_only)
        elif a.cmd == "collect-merge":
            batch.collect_merge(a.run)
        elif a.cmd == "stats":
            print(json.dumps(report.stats(a.run), indent=1))
        elif a.cmd == "leaks":
            report.leak_report(a.run)
        elif a.cmd == "roundtrip":
            from . import roundtrip
            roundtrip.main(a.run, a.model, a.top_k)
        elif a.cmd == "dupes":
            from . import dupes
            dupes.main(a.run, a.drop_twins, a.near, a.threshold)
        elif a.cmd == "export":
            report.export(a.run, filtered=not a.unfiltered, source=a.source)


if __name__ == "__main__":
    main()
