"""Turn the ARENA inventory into generation inputs.

One entry per operation (function and method forms folded together), each with a docstring
excerpt, where the curriculum uses it, example lines and a hook budget. Entries are grouped
into shards of related symbols, ordered by where the curriculum introduces them.

  python -m hooks inputs      # writes data/inputs/<shard>.json and data/inputs/index.json
"""
from __future__ import annotations

import collections
import csv
import json
import math
import re

from . import config

HOOK_NAME_OK = re.compile(r"^(blocks\.\{layer\}\.|hook_|ln_final\.|embed\.|pos_embed\.|unembed\.|get_act_name\()")


def load():
    inv = json.loads((config.DATA / "arena_symbols.json").read_text())
    sections = json.loads((config.DATA / "arena_sections.json").read_text())
    docs_path = config.DATA / "docs.json"
    docs = json.loads(docs_path.read_text()) if docs_path.exists() else {}
    return inv, sections, docs


def usage_by_symbol(sections: dict) -> dict:
    """Per symbol: total uses, uses in learner-written code, first section, and where it is used most."""
    st = collections.defaultdict(lambda: {"uses": 0, "sol": 0, "first": None, "where": collections.Counter()})
    for s in sections["sections"]:
        for ss in s["subsections"]:
            for q, (u, sol) in ss["symbols"].items():
                e = st[q]
                e["uses"] += u
                e["sol"] += sol
                e["first"] = e["first"] or s["section"]
                e["where"][f'{s["section"]} {s["title"]} / {ss["subsection"]}'] += u
    return st


def canonical(q: str, calls: int, docs: dict) -> str:
    """Fold method forms into the function form when a documented function of the same name exists."""
    def documented(name):
        return bool(docs.get(name, {}).get("doc"))

    last = q.split(".")[-1]
    if q.startswith("torch.Tensor.") and calls > 0 and documented("torch." + last):
        return "torch." + last
    if q.startswith("torch.nn.functional.") and documented("torch." + last):
        return "torch." + last
    if q.startswith("numpy.ndarray.") and calls > 0 and documented("numpy." + last):
        return "numpy." + last
    return q


def kind_of(q: str, calls: int, category: str) -> str:
    parts = q.split(".")
    last = parts[-1]
    if last[:1].isupper():
        return "class"
    owner_is_class = any(p[:1].isupper() for p in parts[1:-1])
    if calls > 0:
        return "method" if owner_is_class else "function"
    return "attribute" if owner_is_class else "constant or module"


def tier_of(library: str, category: str, sol: int) -> int:
    if category == "third-party" and library in config.CORE_LIBS:
        return 1 if sol > 0 else 2
    if category == "third-party" and sol > 0:
        return 2
    return 3


def build_entries(inv: dict, sections: dict, docs: dict) -> list[dict]:
    st = usage_by_symbol(sections)
    order = {s: i for i, s in enumerate(sections["section_order"])}
    entries: dict[str, dict] = {}
    for q, sym in inv["symbols"].items():
        if sym["category"] == "arena-local" or q not in st:
            continue
        cid = canonical(q, sym["calls"], docs)
        e = entries.setdefault(cid, {"id": cid, "library": sym["library"], "category": sym["category"], "forms": set(),
                                     "uses": 0, "written_by_learner": 0, "calls": 0, "first": None,
                                     "where": collections.Counter(), "arena_examples": []})
        e["forms"].add(q)
        if cid != q:
            e["forms"].add(cid)
        u = st[q]
        e["uses"] += u["uses"]
        e["written_by_learner"] += u["sol"]
        e["calls"] += sym["calls"]
        if u["first"] and (e["first"] is None or order[u["first"]] < order[e["first"]]):
            e["first"] = u["first"]
        e["where"].update(u["where"])
        for ex in sym.get("examples", []):
            if len(e["arena_examples"]) < 3 and ex["code"] not in e["arena_examples"]:
                e["arena_examples"].append(ex["code"])
    patterns = collections.defaultdict(list)
    pfile = config.DATA / "arena_einops_patterns_by_section.csv"
    if pfile.exists():
        for p in csv.DictReader(pfile.open()):
            if p["pattern"] not in patterns[p["function"]]:
                patterns[p["function"]].append(p["pattern"])
    out = []
    for e in entries.values():
        tier = tier_of(e["library"], e["category"], e["written_by_learner"])
        d = {
            "id": e["id"], "kind": kind_of(e["id"], e["calls"], e["category"]), "library": e["library"],
            "forms": sorted(e["forms"]),
            "doc": docs.get(e["id"], {}).get("doc") or next((docs[f]["doc"] for f in sorted(e["forms"]) if docs.get(f, {}).get("doc")), ""),
            "uses": e["uses"], "written_by_learner": e["written_by_learner"], "first_section": e["first"],
            "where": [w for w, _ in e["where"].most_common(4)], "arena_examples": e["arena_examples"],
            "tier": tier, "hook_budget": list(config.TIERS[tier]),
        }
        if e["id"] in patterns:
            d["arena_patterns"] = patterns[e["id"]]
        d["_category"] = e["category"]
        out.append(d)
    # TransformerLens activation names: learners forget these strings as much as function names
    for h in inv.get("hook_names", []):
        if HOOK_NAME_OK.match(h["name"]) and not h["name"].endswith("_"):
            secs = sorted({p.split()[0] for p in h["parts"]}, key=lambda s: order.get(s, 999))
            out.append({"id": "hook_name:" + h["name"], "kind": "hook_name", "library": "transformer_lens", "forms": [h["name"]],
                        "doc": "", "uses": h["uses"], "written_by_learner": 0, "first_section": secs[0] if secs else None,
                        "where": h["parts"][:4], "arena_examples": [], "tier": 2, "hook_budget": list(config.TIERS[2]),
                        "_category": "third-party"})
    return out


def bucket_of(e: dict, lib_sizes: dict) -> str:
    lib, q, cat = e["library"], e["id"], e["_category"]
    if e["kind"] == "hook_name":
        return "transformer-lens-hook-names"
    if cat == "builtins":
        return "python-builtins"
    if cat == "stdlib":
        return "python-stdlib"
    if lib == "torch":
        p = q.split(".")
        if q.startswith("torch.nn."):
            return "torch-nn"
        if len(p) == 2 or p[1] in ("Tensor", "linalg", "special", "fft", "return_types", "func"):
            return "torch-core"
        return "torch-other"
    if lib_sizes.get(lib, 0) >= 12:
        return lib.replace("_", "-").lower()
    return "other-libraries"


def build_shards(entries: list[dict], sections: dict) -> list[dict]:
    order = {s: i for i, s in enumerate(sections["section_order"])}
    lib_sizes = collections.Counter(e["library"] for e in entries if e["_category"] == "third-party")
    buckets = collections.defaultdict(list)
    for e in entries:
        buckets[bucket_of(e, lib_sizes)].append(e)
    shards = []
    for b in sorted(buckets):
        items = buckets[b]
        by_lib = b in ("other-libraries", "python-stdlib")
        items.sort(key=lambda e: ((e["library"],) if by_lib else ()) + (order.get(e["first_section"], 999), -e["written_by_learner"], e["id"]))
        k = max(1, math.ceil(len(items) / config.SHARD_SIZE))
        size = math.ceil(len(items) / k)
        ids = [e["id"] for e in items]
        for i in range(k):
            chunk = items[i * size:(i + 1) * size]
            if not chunk:
                continue
            chunk_ids = {e["id"] for e in chunk}
            shards.append({
                "shard": f"{b}-{i + 1:02d}", "bucket": b,
                "neighbours": [x for x in ids if x not in chunk_ids],
                "entries": [{k2: v for k2, v in e.items() if not k2.startswith("_")} for e in chunk],
            })
    return shards


def main() -> None:
    inv, sections, docs = load()
    entries = build_entries(inv, sections, docs)
    shards = build_shards(entries, sections)
    out = config.DATA / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    index = []
    for s in shards:
        (out / f"{s['shard']}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
        tiers = collections.Counter(e["tier"] for e in s["entries"])
        index.append({"shard": s["shard"], "entries": len(s["entries"]), "tier1": tiers[1], "tier2": tiers[2], "tier3": tiers[3],
                      "with_doc": sum(1 for e in s["entries"] if e["doc"]),
                      "max_hooks": sum(e["hook_budget"][1] for e in s["entries"]),
                      "chars": len(json.dumps(s, ensure_ascii=False))})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    n = sum(i["entries"] for i in index)
    print(f"entries: {n} in {len(index)} shards; with a doc: {sum(i['with_doc'] for i in index)}; "
          f"tiers 1/2/3: {sum(i['tier1'] for i in index)}/{sum(i['tier2'] for i in index)}/{sum(i['tier3'] for i in index)}; "
          f"hook budget (max): {sum(i['max_hooks'] for i in index)}")


def load_shards() -> list[dict]:
    d = config.DATA / "inputs"
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json")) if p.name != "index.json"]
