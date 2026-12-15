"""Generate and merge hooks through the Anthropic Message Batches API.

A run lives in runs/<name>/:
  state.json            batch ids and what was submitted
  gen/<model>/<shard>.json    cleaned candidate hooks per model
  merged/<shard>.json         merged hooks, sources mapped back to model keys
  raw/<custom_id>.txt         the model's reply as received
  usage.json                  tokens per model and an estimated cost

Commands (see `python -m hooks --help`): submit-gen, collect-gen, submit-merge, collect-merge, status, smoke.
Batches are half price and usually finish within an hour; results stay downloadable for 29 days.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

from . import config, parse
from .inputs import load_shards

LABELS = "ABCDEFGH"


# ---------------------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------------------
def load_env() -> None:
    env = config.ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def client():
    import anthropic

    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (export it, or put it in .env; never commit it).")
    return anthropic.Anthropic()


def run_dir(run: str) -> Path:
    d = config.RUNS / run
    for sub in ("gen", "merged", "raw"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def read_state(run: str) -> dict:
    p = run_dir(run) / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"gen": [], "merge": []}


def write_state(run: str, state: dict) -> None:
    (run_dir(run) / "state.json").write_text(json.dumps(state, indent=1))


def prompt(name: str) -> str:
    return (config.PROMPTS / f"{name}.md").read_text().replace("{MERGE_CAP}", str(config.MERGE_CAP))


def _system(text: str) -> list[dict]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _user(payload: dict) -> list[dict]:
    return [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


# ---------------------------------------------------------------------------------------
# request builders (pure functions: the tests exercise these without a network)
# ---------------------------------------------------------------------------------------
def gen_custom_id(model_key: str, shard_id: str) -> str:
    return f"g-{model_key}-{shard_id}"[:64]


def merge_custom_id(shard_id: str) -> str:
    return f"m-{shard_id}"[:64]


def gen_payload(shard: dict) -> dict:
    return {"entries": shard["entries"], "neighbours": shard.get("neighbours", [])}


def build_gen_requests(shards: list[dict], models: dict[str, str]) -> list[dict]:
    system = _system(prompt("generator"))
    return [{"custom_id": gen_custom_id(key, s["shard"]),
             "params": {"model": model, "max_tokens": config.GEN_MAX_TOKENS, "system": system, "messages": _user(gen_payload(s))}}
            for key, model in models.items() for s in shards]


def blind_labels(shard_id: str, model_keys: list[str]) -> dict[str, str]:
    """label -> model key, shuffled per shard (seeded by the shard id) so the merger cannot learn an order."""
    keys = sorted(model_keys)
    random.Random(int(hashlib.sha256(shard_id.encode()).hexdigest(), 16)).shuffle(keys)
    return {LABELS[i]: k for i, k in enumerate(keys)}


def build_merge_request(shard: dict, candidates: dict[str, dict], merger: str) -> tuple[dict, dict[str, str]]:
    """`candidates` maps model key -> cleaned generation output for this shard."""
    labels = blind_labels(shard["shard"], list(candidates))
    payload = {"entries": shard["entries"], "neighbours": shard.get("neighbours", []),
               "candidates": {lab: candidates[key]["entries"] for lab, key in labels.items()}}
    req = {"custom_id": merge_custom_id(shard["shard"]),
           "params": {"model": merger, "max_tokens": config.MERGE_MAX_TOKENS, "system": _system(prompt("merger")), "messages": _user(payload)}}
    return req, labels


def relabel(merged: dict, labels: dict[str, str]) -> dict:
    """Replace writer labels with model keys in a checked merge output."""
    for e in merged["entries"]:
        for h in e["hooks"]:
            h["sources"] = [labels.get(s, s) for s in h["sources"]]
        for r in e["rejected"]:
            r["source"] = labels.get(r["source"], r["source"])
    return merged


# ---------------------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------------------
def submit(requests: list[dict], dry_run: Path | None = None) -> str | None:
    if dry_run:
        dry_run.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n")
        print(f"dry run: {len(requests)} requests written to {dry_run}")
        return None
    batch = client().messages.batches.create(requests=requests)
    print(f"submitted batch {batch.id}: {len(requests)} requests")
    return batch.id


def batch_results(batch_id: str):
    """Yield (custom_id, ok, text, stop_reason, usage dict, error string) for a finished batch."""
    for item in client().messages.batches.results(batch_id):
        r = item.result
        if r.type != "succeeded":
            yield item.custom_id, False, "", None, {}, r.type
            continue
        msg = r.message
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        usage = {"input_tokens": getattr(msg.usage, "input_tokens", 0) or 0, "output_tokens": getattr(msg.usage, "output_tokens", 0) or 0,
                 "cache_read_input_tokens": getattr(msg.usage, "cache_read_input_tokens", 0) or 0,
                 "cache_creation_input_tokens": getattr(msg.usage, "cache_creation_input_tokens", 0) or 0}
        yield item.custom_id, True, text, msg.stop_reason, usage, ""


def status(run: str) -> bool:
    """Print each batch's state. Returns True when every batch has ended."""
    state, c, done = read_state(run), client(), True
    for stage in ("gen", "merge"):
        for b in state[stage]:
            info = c.messages.batches.retrieve(b["id"])
            rc = info.request_counts
            print(f"{stage:5s} {b['id']}  {info.processing_status:12s} succeeded {rc.succeeded} errored {rc.errored} "
                  f"processing {rc.processing} expired {rc.expired} canceled {rc.canceled}")
            done = done and info.processing_status == "ended"
    return done


def wait(run: str, every_s: int = 60) -> None:
    while not status(run):
        time.sleep(every_s)


def _add_usage(run: str, model: str, usage: dict) -> None:
    p = run_dir(run) / "usage.json"
    u = json.loads(p.read_text()) if p.exists() else {}
    m = u.setdefault(model, {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0})
    m["requests"] += 1
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        m[k] += usage.get(k, 0)
    p.write_text(json.dumps(u, indent=1))


# ---------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------
def pick_shards(only: list[str] | None) -> list[dict]:
    shards = load_shards()
    if only:
        shards = [s for s in shards if any(s["shard"] == o or s["shard"].startswith(o) for o in only)]
    if not shards:
        raise SystemExit("no shards selected (run `python -m hooks inputs` first?)")
    return shards


def submit_gen(run: str, model_keys: list[str], only: list[str] | None = None, dry_run: bool = False, missing_only: bool = False) -> None:
    shards = pick_shards(only)
    models = {k: config.MODELS[k] for k in model_keys}
    reqs = build_gen_requests(shards, models)
    d = run_dir(run)
    if missing_only:
        reqs = [r for r in reqs if not (d / "gen" / r["custom_id"].split("-", 2)[1] / (r["custom_id"].split("-", 2)[2] + ".json")).exists()]
        if not reqs:
            print("nothing missing")
            return
    bid = submit(reqs, d / "requests_gen.jsonl" if dry_run else None)
    if bid:
        state = read_state(run)
        state["gen"].append({"id": bid, "requests": len(reqs), "models": model_keys, "submitted": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_state(run, state)


def collect_gen(run: str) -> dict:
    """Download finished generation batches, clean them and report what needs redoing."""
    d, shards = run_dir(run), {s["shard"]: s for s in load_shards()}
    report = {"ok": 0, "redo": []}
    state = read_state(run)
    for b in state["gen"]:
        if b.get("collected"):  # already downloaded: collecting it again would double-count usage and re-list old failures
            continue
        for cid, ok, text, stop, usage, err in batch_results(b["id"]):
            _, key, shard_id = cid.split("-", 2)
            (d / "raw" / f"{cid}.txt").write_text(text)
            if ok:
                _add_usage(run, config.MODELS.get(key, key), usage)
            if not ok or stop == "max_tokens" or shard_id not in shards:
                report["redo"].append({"custom_id": cid, "why": err or stop or "unknown shard"})
                continue
            try:
                cleaned, problems, missing = parse.check_generation(parse.extract_json(text), shards[shard_id])
            except ValueError as e:
                report["redo"].append({"custom_id": cid, "why": f"unparseable: {e}"})
                continue
            if missing:
                report["redo"].append({"custom_id": cid, "why": f"{len(missing)} entries missing"})
                continue
            out = d / "gen" / key
            out.mkdir(parents=True, exist_ok=True)
            cleaned["problems"] = problems
            (out / f"{shard_id}.json").write_text(json.dumps(cleaned, indent=1, ensure_ascii=False))
            report["ok"] += 1
        b["collected"] = True
    write_state(run, state)
    (d / "collect_gen_report.json").write_text(json.dumps(report, indent=1))
    print(f"generation: {report['ok']} shard outputs saved; {len(report['redo'])} to redo "
          f"(`submit-gen --missing-only` resubmits them)")
    for r in report["redo"]:
        print("  redo", r["custom_id"], "-", r["why"])
    return report


def gen_outputs(run: str, shard_id: str) -> dict[str, dict]:
    out = {}
    for key in config.MODELS:
        p = run_dir(run) / "gen" / key / f"{shard_id}.json"
        if p.exists():
            out[key] = json.loads(p.read_text())
    return out


def submit_merge(run: str, merger: str | None = None, only: list[str] | None = None, dry_run: bool = False,
                 min_writers: int = 2, missing_only: bool = False) -> None:
    merger = merger or config.MERGER
    d, reqs, maps, skipped = run_dir(run), [], {}, []
    for s in pick_shards(only):
        if missing_only and (d / "merged" / f"{s['shard']}.json").exists():
            continue
        cands = gen_outputs(run, s["shard"])
        if len(cands) < min_writers:
            skipped.append(s["shard"])
            continue
        req, labels = build_merge_request(s, cands, merger)
        reqs.append(req)
        maps[s["shard"]] = labels
    if skipped:
        print(f"skipped {len(skipped)} shards with fewer than {min_writers} candidate sets: {skipped}")
    if not reqs:
        print("nothing to merge")
        return
    mp = d / "merge_labels.json"
    allmaps = json.loads(mp.read_text()) if mp.exists() else {}
    allmaps.update(maps)
    mp.write_text(json.dumps(allmaps, indent=1))
    bid = submit(reqs, d / "requests_merge.jsonl" if dry_run else None)
    if bid:
        state = read_state(run)
        state["merge"].append({"id": bid, "requests": len(reqs), "merger": merger, "submitted": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_state(run, state)


def collect_merge(run: str) -> dict:
    d, shards = run_dir(run), {s["shard"]: s for s in load_shards()}
    maps = json.loads((d / "merge_labels.json").read_text())
    report = {"ok": 0, "redo": []}
    state = read_state(run)
    for b in state["merge"]:
        if b.get("collected"):
            continue
        for cid, ok, text, stop, usage, err in batch_results(b["id"]):
            shard_id = cid.split("-", 1)[1]
            (d / "raw" / f"{cid}.txt").write_text(text)
            if ok:
                _add_usage(run, b.get("merger", config.MERGER) + " (merge)", usage)
            if not ok or stop == "max_tokens" or shard_id not in shards:
                report["redo"].append({"custom_id": cid, "why": err or stop or "unknown shard"})
                continue
            labels = maps[shard_id]
            try:
                cleaned, problems, missing = parse.check_merge(parse.extract_json(text), shards[shard_id], list(labels))
            except ValueError as e:
                report["redo"].append({"custom_id": cid, "why": f"unparseable: {e}"})
                continue
            if missing:
                report["redo"].append({"custom_id": cid, "why": f"{len(missing)} entries missing"})
                continue
            cleaned = relabel(cleaned, labels)
            cleaned["problems"] = problems
            cleaned["merger"] = b.get("merger", config.MERGER)
            (d / "merged" / f"{shard_id}.json").write_text(json.dumps(cleaned, indent=1, ensure_ascii=False))
            report["ok"] += 1
        b["collected"] = True
    write_state(run, state)
    (d / "collect_merge_report.json").write_text(json.dumps(report, indent=1))
    print(f"merge: {report['ok']} shards saved; {len(report['redo'])} to redo (`submit-merge --missing-only` resubmits them)")
    for r in report["redo"]:
        print("  redo", r["custom_id"], "-", r["why"])
    return report


def smoke(run: str, model_key: str, shard_id: str) -> None:
    """One shard, one model, synchronously (streamed). Full price; use it to check the prompt and parsing before a batch."""
    shard = pick_shards([shard_id])[0]
    c = client()
    with c.messages.stream(model=config.MODELS[model_key], max_tokens=config.GEN_MAX_TOKENS,
                           system=_system(prompt("generator")), messages=_user(gen_payload(shard))) as stream:
        msg = stream.get_final_message()
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    d = run_dir(run)
    (d / "raw" / f"smoke-{model_key}-{shard['shard']}.txt").write_text(text)
    cleaned, problems, missing = parse.check_generation(parse.extract_json(text), shard)
    out = d / "gen" / model_key
    out.mkdir(parents=True, exist_ok=True)
    if not missing:
        cleaned["problems"] = problems
        (out / f"{shard['shard']}.json").write_text(json.dumps(cleaned, indent=1, ensure_ascii=False))
    print(f"{shard['shard']} on {model_key}: {len(cleaned['entries'])} entries, {sum(len(e['hooks']) for e in cleaned['entries'])} hooks, "
          f"stop {msg.stop_reason}, in {msg.usage.input_tokens} out {msg.usage.output_tokens} tokens; "
          f"{len(problems)} problems, {len(missing)} missing")
