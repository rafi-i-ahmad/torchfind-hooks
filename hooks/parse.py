"""Read and check model output. Nothing here calls the API."""
from __future__ import annotations

import json
import re

from . import config

_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n|\n```\s*$")


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating code fences and stray prose."""
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(t[start:])
    return obj


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().rstrip(".;,")


def _clean_hook(h: dict, problems: list, where: str) -> dict | None:
    if not isinstance(h, dict) or not str(h.get("text", "")).strip():
        problems.append(f"{where}: hook without text")
        return None
    out = {"text": _clean_text(h["text"]), "type": h.get("type", "intent")}
    if out["type"] not in config.HOOK_TYPES:
        problems.append(f"{where}: unknown type {out['type']!r} -> intent")
        out["type"] = "intent"
    if h.get("example"):
        out["example"] = str(h["example"]).strip()
    return out


def check_generation(obj: dict, shard: dict) -> tuple[dict, list[str], list[str]]:
    """Return (cleaned output in input order, problems, missing ids). Missing ids mean the request must be redone."""
    problems: list[str] = []
    got = {}
    for e in obj.get("entries", []) if isinstance(obj, dict) else []:
        if isinstance(e, dict) and "id" in e:
            got.setdefault(e["id"], e)
    want = [e["id"] for e in shard["entries"]]
    extra = [i for i in got if i not in set(want)]
    if extra:
        problems.append(f"{len(extra)} ids not in the input were dropped: {extra[:3]}")
    missing = [i for i in want if i not in got]
    entries = []
    for i in want:
        if i not in got:
            continue
        e = got[i]
        hooks = [h for h in (_clean_hook(h, problems, i) for h in e.get("hooks", [])) if h]
        seen, uniq = set(), []
        for h in hooks:
            if h["text"].lower() not in seen:
                seen.add(h["text"].lower())
                uniq.append(h)
        if not uniq:
            problems.append(f"{i}: no usable hooks")
        entries.append({"id": i, "hooks": uniq, "confusable_with": [str(c) for c in e.get("confusable_with", [])][:5]})
    return {"entries": entries}, problems, missing


def check_merge(obj: dict, shard: dict, labels: list[str]) -> tuple[dict, list[str], list[str]]:
    """As check_generation, for merger output. `labels` are the writer labels shown to the merger."""
    problems: list[str] = []
    allowed = set(labels) | {"merge"}
    got = {}
    for e in obj.get("entries", []) if isinstance(obj, dict) else []:
        if isinstance(e, dict) and "id" in e:
            got.setdefault(e["id"], e)
    want = [e["id"] for e in shard["entries"]]
    budget = {e["id"]: e.get("hook_budget", [0, config.MERGE_CAP])[1] for e in shard["entries"]}
    missing = [i for i in want if i not in got]
    entries = []
    for i in want:
        if i not in got:
            continue
        e = got[i]
        hooks = []
        for h in e.get("hooks", []):
            c = _clean_hook(h, problems, i)
            if not c:
                continue
            src = [s for s in h.get("sources", []) if s in allowed]
            if not src:
                problems.append(f"{i}: hook without a valid source kept as 'merge': {c['text'][:40]}")
                src = ["merge"]
            c["sources"] = src
            if h.get("edited"):
                c["edited"] = True
            hooks.append(c)
        cap = min(config.MERGE_CAP, budget[i]) if budget[i] else config.MERGE_CAP
        if len(hooks) > cap:
            problems.append(f"{i}: {len(hooks)} hooks, trimmed to {cap}")
            hooks = hooks[:cap]
        rejected = []
        for r in e.get("rejected", []):
            if isinstance(r, dict) and r.get("text") and r.get("source") in allowed:
                reason = r.get("reason") if r.get("reason") in config.REJECT_REASONS else "not_learner_voice"
                rejected.append({"text": _clean_text(r["text"]), "source": r["source"], "reason": reason, "note": str(r.get("note", ""))[:200]})
        entries.append({"id": i, "hooks": hooks, "confusable_with": [str(c) for c in e.get("confusable_with", [])][:5], "rejected": rejected})
    return {"entries": entries}, problems, missing


_COMMON = {"where", "mean", "shape", "size", "tensor", "float", "norm", "cross", "solve", "item", "stack", "zeros", "ones", "rand",
           "gather", "values", "indices", "sort", "split", "repeat", "expand", "view", "type", "data", "grad", "long", "bool", "half",
           "double", "round", "floor", "clip", "clamp", "print", "list", "dict", "tuple", "range", "filter", "format", "index", "count",
           "join", "copy", "update", "open", "next", "iter", "slice", "super", "float", "abs", "all", "any", "max", "min", "sum", "len",
           "map", "zip", "set", "str", "int", "log", "exp", "sin", "cos", "dot", "eye", "to", "T"}


def name_leak(entry: dict, text: str) -> bool:
    """Mechanical check: does the hook contain the identifier itself (ignoring names that are ordinary words)?"""
    names = {f.split(".")[-1].lower() for f in entry.get("forms", [])} | {entry["id"].split(".")[-1].lower()}
    words = set(re.findall(r"[a-z_0-9]+", text.lower()))
    return bool({n for n in names if len(n) > 3 and n not in _COMMON and n in words})
