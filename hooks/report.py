"""Numbers about a run: a cost estimate before it, per-model statistics and the final export after it."""
from __future__ import annotations

import collections
import json

from . import config, parse
from .inputs import load_shards

# USD per million tokens (input, output), from https://platform.claude.com/docs/en/models/overview on 2026-12-15.
# Batch requests are half price. Check the page before trusting an estimate.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-fable-5-2": (8.0, 40.0)}
CHARS_PER_TOKEN = 2.5  # the current tokenizer: about 2.5M characters per 1M tokens
CHARS_PER_HOOK = 135  # JSON characters per generated hook, measured on the pilot
MERGE_OUT_FACTOR = 1.9  # merged output characters relative to one writer's output, measured on the pilot


def estimate(model_keys: list[str], merger: str | None = None, thinking_factor: float = 1.0) -> dict:
    """Rough token and cost estimate. `thinking_factor` is thinking tokens per visible output token (a guess)."""
    merger = merger or config.MERGER
    system = len((config.PROMPTS / "generator.md").read_text())
    msys = len((config.PROMPTS / "merger.md").read_text())
    rows, total = [], 0.0
    shards = load_shards()
    gen_in = sum(len(json.dumps({"entries": s["entries"], "neighbours": s["neighbours"]}, ensure_ascii=False)) + system for s in shards)
    gen_out = sum(sum((e["hook_budget"][0] + e["hook_budget"][1]) / 2 for e in s["entries"]) * CHARS_PER_HOOK + 60 * len(s["entries"]) for s in shards)
    for k in model_keys:
        pin, pout = PRICES[config.MODELS[k]]
        tin, tout = gen_in / CHARS_PER_TOKEN, gen_out / CHARS_PER_TOKEN * (1 + thinking_factor)
        cost = (tin * pin + tout * pout) / 1e6 / 2
        rows.append({"stage": f"generate ({k})", "requests": len(shards), "input_tokens": round(tin), "output_tokens": round(tout), "batch_usd": round(cost, 2)})
        total += cost
    pin, pout = PRICES[merger]
    tin = (gen_in - system * len(shards) + msys * len(shards) + gen_out * len(model_keys)) / CHARS_PER_TOKEN
    tout = gen_out * MERGE_OUT_FACTOR / CHARS_PER_TOKEN * (1 + thinking_factor)
    cost = (tin * pin + tout * pout) / 1e6 / 2
    rows.append({"stage": "merge", "requests": len(shards), "input_tokens": round(tin), "output_tokens": round(tout), "batch_usd": round(cost, 2)})
    total += cost
    return {"rows": rows, "total_batch_usd": round(total, 2), "assumptions": {
        "chars_per_token": CHARS_PER_TOKEN, "thinking_tokens_per_output_token": thinking_factor,
        "hooks_per_entry": "midpoint of each entry's budget", "prices": "see PRICES in hooks/report.py"}}


def print_estimate(model_keys: list[str], merger: str | None, thinking_factor: float) -> None:
    e = estimate(model_keys, merger, thinking_factor)
    for r in e["rows"]:
        print(f"{r['stage']:20s} {r['requests']:3d} requests  in {r['input_tokens']:>9,d}  out {r['output_tokens']:>9,d}  ~${r['batch_usd']:.2f}")
    print(f"total (batch prices, rough): ~${e['total_batch_usd']:.2f}   assumptions: {e['assumptions']}")


def _merged(run: str) -> list[dict]:
    d = config.RUNS / run / "merged"
    return [json.loads(p.read_text()) | {"shard": p.stem} for p in sorted(d.glob("*.json"))]


def stats(run: str) -> dict:
    """Per-model contribution to the merged set, as the merger judged it."""
    merged = _merged(run)
    kept = [h for m in merged for e in m["entries"] for h in e["hooks"]]
    models = sorted({s for h in kept for s in h["sources"] if s != "merge"})
    cand = collections.Counter()
    for k in models:
        for p in (config.RUNS / run / "gen" / k).glob("*.json"):
            cand[k] += sum(len(e["hooks"]) for e in json.loads(p.read_text())["entries"])
    out = {"shards": len(merged), "entries": sum(len(m["entries"]) for m in merged), "final_hooks": len(kept),
           "by_number_of_models": dict(sorted(collections.Counter(len([s for s in h["sources"] if s != "merge"]) for h in kept).items())),
           "per_model": {}}
    for k in models:
        rej = collections.Counter(r["reason"] for m in merged for e in m["entries"] for r in e["rejected"] if r["source"] == k)
        out["per_model"][k] = {"candidates": cand[k], "final_hooks_it_proposed": sum(1 for h in kept if k in h["sources"]),
                               "only_it_proposed": sum(1 for h in kept if [s for s in h["sources"] if s != "merge"] == [k]),
                               "rejected": dict(rej)}
    (config.RUNS / run / "stats.json").write_text(json.dumps(out, indent=1))
    return out


def export_source(run: str, filtered: bool = True, source: str = "auto"):
    """The folder to export: merged/, deduped/ (duplicate check) or filtered/ (round-trip filter)."""
    d = config.RUNS / run
    if source == "auto":
        have = [s for s in ("filtered", "deduped") if (d / s).is_dir()] if filtered else []
        if len(have) > 1:
            raise SystemExit(f"runs/{run} has both filtered/ and deduped/: pass --source filtered, deduped or merged")
        source = have[0] if have else "merged"
    if not (d / source).is_dir():
        raise SystemExit(f"runs/{run}/{source} does not exist")
    return d / source


def export(run: str, filtered: bool = True, source: str = "auto") -> None:
    """Write out/hooks.json (what Torchfind indexes) and out/section_priors.json (what its ranking boost needs)."""
    config.OUT.mkdir(exist_ok=True)
    src = export_source(run, filtered, source)
    meta = {e["id"]: e for s in load_shards() for e in s["entries"]}
    entries = []
    for p in sorted(src.glob("*.json")):
        for e in json.loads(p.read_text())["entries"]:
            m = meta.get(e["id"], {})
            entries.append({"id": e["id"], "kind": m.get("kind", ""), "library": m.get("library", ""), "forms": m.get("forms", [e["id"]]),
                            "first_section": m.get("first_section"), "tier": m.get("tier"),
                            "hooks": [{k: h[k] for k in ("text", "type", "example") if k in h} for h in e["hooks"]],
                            "confusable_with": e.get("confusable_with", [])})
    (config.OUT / "hooks.json").write_text(json.dumps({"source": src.name, "entries": entries}, indent=1, ensure_ascii=False))
    sections = json.loads((config.DATA / "arena_sections.json").read_text())
    form_to_id = {f: e["id"] for e in entries for f in e["forms"]}
    priors = {"section_order": sections["section_order"], "sections": {}}
    for s in sections["sections"]:
        agg = collections.defaultdict(lambda: [0, 0])
        for q, (u, sol) in s["symbols"].items():
            if q in form_to_id:
                agg[form_to_id[q]][0] += u
                agg[form_to_id[q]][1] += sol
        priors["sections"][s["section"]] = {"title": s["title"], "symbols": dict(agg)}
    (config.OUT / "section_priors.json").write_text(json.dumps(priors, ensure_ascii=False))
    print(f"exported {len(entries)} entries, {sum(len(e['hooks']) for e in entries)} hooks from runs/{run}/{src.name} to out/")


def leak_report(run: str) -> None:
    meta = {e["id"]: e for s in load_shards() for e in s["entries"]}
    n = 0
    for m in _merged(run):
        for e in m["entries"]:
            for h in e["hooks"]:
                if e["id"] in meta and parse.name_leak(meta[e["id"]], h["text"]):
                    n += 1
                    print(f"leak? {e['id']}: {h['text']}")
    print(f"{n} possible identifier leaks")
