"""Duplicate check: a hook whose text also sits on another entry cannot tell the two apart.

Two cases, told apart by name alone:

- Twins. The entries are the same operation under another library or class (`numpy.log` and `torch.log`,
  `TransformerBridge.to_tokens` and `SAETransformerBridge.to_tokens`): they share their final name. A tie between
  them is the right search result, so the hook stays on both and is only reported.
- Anything else (`torch.float` and `torch.float32` both carrying "np.single equivalent dtype"). The hook cannot say
  which entry is meant, so it is dropped from every entry that has it.

  python -m hooks dupes --run full                  # same text, ignoring case, spacing and closing punctuation
  python -m hooks dupes --run full --drop-twins     # drop the ties as well
  python -m hooks dupes --run full --near hotchpotch/bekko-embedding-v1-a25m    # also list near-duplicates

`--near` needs `sentence-transformers` and never drops anything: on the full run the closest pairs were mirrored
contrast hooks ("key weights, not query weights" against "query weights, not key weights"), which are correct and
opposite in meaning. The list shows which hooks the embedding model cannot separate.

Writes runs/<run>/deduped/ and runs/<run>/dupes_report.json. Nothing is deleted from merged/.
"""
from __future__ import annotations

import collections
import json
import re

from . import config
from .inputs import load_shards


def normalise(text: str) -> str:
    """Lower case, single spaces, no closing punctuation. Symbols stay: "the + operator" and "the @ operator" differ."""
    return re.sub(r"\s+", " ", text.lower()).strip().rstrip(".;,!?").strip()


def leaf(name: str) -> str:
    """Final name of an id or form: `torch.Tensor.T` -> `t`, `hook_name:hook_pattern` -> `hook_pattern`."""
    return name.split(":")[-1].split(".")[-1].lower()


def find_duplicates(entries: list[dict], forms: dict[str, list[str]] | None = None) -> list[dict]:
    """Groups of entries sharing a hook text. Each group: {"text", "entries": [ids], "twins": bool}.

    `forms` maps an entry id to its equivalent spellings; a group is twins when every pair of its entries shares a
    final name among their ids and forms.
    """
    forms = forms or {}
    names = lambda i: {leaf(i)} | {leaf(f) for f in forms.get(i, [])}
    owners: dict[str, list[str]] = collections.defaultdict(list)
    shown: dict[str, str] = {}
    for e in entries:
        for t in {normalise(h["text"]) for h in e["hooks"]}:
            owners[t].append(e["id"])
        for h in e["hooks"]:
            shown.setdefault(normalise(h["text"]), h["text"])
    groups = []
    for t, ids in owners.items():
        if len(ids) < 2:
            continue
        twins = all(names(a) & names(b) for k, a in enumerate(ids) for b in ids[k + 1:])
        groups.append({"text": shown[t], "entries": sorted(ids), "twins": twins})
    return sorted(groups, key=lambda g: (g["twins"], g["text"]))


def near_duplicates(entries: list[dict], vectors, threshold: float, forms: dict[str, list[str]] | None = None) -> list[dict]:
    """Pairs of hooks on different entries with cosine >= threshold that are not exact duplicates. Report only."""
    import numpy as np

    forms = forms or {}
    names = lambda i: {leaf(i)} | {leaf(f) for f in forms.get(i, [])}
    rows = [(e["id"], h["text"]) for e in entries for h in e["hooks"]]
    v = np.asarray(vectors, dtype=np.float32)
    owner = np.array([r[0] for r in rows])
    sims = v @ v.T
    sims[owner[:, None] == owner[None, :]] = -1.0
    pairs = []
    for i, j in np.argwhere(np.triu(sims, 1) >= threshold):
        (a, ta), (b, tb) = rows[i], rows[j]
        if normalise(ta) != normalise(tb):
            pairs.append({"score": round(float(sims[i, j]), 3), "twins": bool(names(a) & names(b)),
                          "a": {"id": a, "text": ta}, "b": {"id": b, "text": tb}})
    return sorted(pairs, key=lambda p: -p["score"])


def main(run: str, drop_twins: bool = False, near: str | None = None, threshold: float = 0.95) -> dict:
    src = config.RUNS / run / "merged"
    files = sorted(src.glob("*.json"))
    if not files:
        raise SystemExit(f"no merged shards in {src}")
    data = [json.loads(p.read_text()) for p in files]
    entries = [e for d in data for e in d["entries"]]
    forms = {e["id"]: e.get("forms", []) for s in load_shards() for e in s["entries"]}
    groups = find_duplicates(entries, forms)
    drop = {(i, normalise(g["text"])) for g in groups if drop_twins or not g["twins"] for i in g["entries"]}
    out = config.RUNS / run / "deduped"
    out.mkdir(exist_ok=True)
    dropped = 0
    for p, d in zip(files, data):
        for e in d["entries"]:
            kept = [h for h in e["hooks"] if (e["id"], normalise(h["text"])) not in drop]
            dropped += len(e["hooks"]) - len(kept)
            e["hooks"] = kept
        (out / p.name).write_text(json.dumps(d, indent=1, ensure_ascii=False))
    report = {"hooks": sum(len(e["hooks"]) for e in entries) + dropped, "dropped_hooks": dropped, "drop_twins": drop_twins,
              "dropped": [g for g in groups if drop_twins or not g["twins"]],
              "ties_kept": [g for g in groups if g["twins"] and not drop_twins],
              "entries_left_without_hooks": [e["id"] for e in entries if not e["hooks"]]}
    if near:
        from .roundtrip import embed

        # embed what was read from merged/, so the list also covers the hooks dropped above
        original = [e for p in files for e in json.loads(p.read_text())["entries"]]
        pairs = near_duplicates(original, embed([h["text"] for e in original for h in e["hooks"]], near), threshold, forms)
        report["near"] = {"model": near, "threshold": threshold, "pairs": pairs}
    (config.RUNS / run / "dupes_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"{report['hooks']} hooks; {len(groups)} texts sit on more than one entry: {len(report['ties_kept'])} ties between twins kept, "
          f"{len(report['dropped'])} dropped ({dropped} hooks); deduped set in runs/{run}/deduped/")
    for g in report["dropped"]:
        print(f"  dropped \"{g['text']}\" from {', '.join(g['entries'])}")
    if near:
        print(f"{len(report['near']['pairs'])} near-duplicate pairs at cosine >= {threshold} listed in runs/{run}/dupes_report.json (none dropped)")
    return report
