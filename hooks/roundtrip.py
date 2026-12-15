"""Round-trip filter: keep a hook only if, used as a query, it finds its own entry.

Each hook is embedded with the same model the search uses. A hook is scored against every
entry as the best cosine similarity to that entry's *other* hooks (its own vector is left
out), so a hook that sits closer to a sibling's hooks than to its own entry's is caught.

  python -m hooks roundtrip --run full --model hotchpotch/bekko-embedding-v1-a25m --top-k 3

Needs `sentence-transformers` (pip install -e ".[embed]"). Writes runs/<run>/filtered/ and
runs/<run>/roundtrip_report.json. Nothing is deleted from merged/.
"""
from __future__ import annotations

import json

from . import config


def rank_own_entry(vectors, owners):
    """For each hook, the rank of its own entry (1 = best) and the entries that outrank it.

    vectors: (n, d) array, L2-normalised. owners: list of n entry ids.
    Returns (ranks, better) where better[i] is a list of (entry_id, score) scoring above the own entry.
    """
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    ids = sorted(set(owners))
    col = {e: j for j, e in enumerate(ids)}
    owner_idx = np.array([col[o] for o in owners])
    sims = v @ v.T
    np.fill_diagonal(sims, -np.inf)  # a hook may not vouch for itself
    best = np.full((len(owners), len(ids)), -np.inf, dtype=np.float32)
    for j in range(len(ids)):
        members = np.where(owner_idx == j)[0]
        if len(members):
            best[:, j] = sims[:, members].max(axis=1)
    own = best[np.arange(len(owners)), owner_idx]
    ranks, better = [], []
    for i in range(len(owners)):
        above = [(ids[j], float(best[i, j])) for j in np.argsort(-best[i]) if best[i, j] > own[i] and j != owner_idx[i]]
        ranks.append(len(above) + 1)
        better.append(above[:3])
    return ranks, better


def embed(texts: list[str], model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name).encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)


def main(run: str, model_name: str, top_k: int = 3) -> None:
    src = config.RUNS / run / "merged"
    files = sorted(src.glob("*.json"))
    data = [json.loads(p.read_text()) for p in files]
    texts, owners, where = [], [], []
    for fi, d in enumerate(data):
        for ei, e in enumerate(d["entries"]):
            for hi, h in enumerate(e["hooks"]):
                texts.append(h["text"])
                owners.append(e["id"])
                where.append((fi, ei, hi))
    ranks, better = rank_own_entry(embed(texts, model_name), owners)
    drop = {w for w, r in zip(where, ranks) if r > top_k}
    out = config.RUNS / run / "filtered"
    out.mkdir(exist_ok=True)
    report = []
    for fi, (p, d) in enumerate(zip(files, data)):
        for ei, e in enumerate(d["entries"]):
            kept = []
            for hi, h in enumerate(e["hooks"]):
                if (fi, ei, hi) in drop:
                    i = where.index((fi, ei, hi))
                    report.append({"id": e["id"], "text": h["text"], "rank": ranks[i], "sources": h.get("sources", []),
                                   "closer_to": [{"id": b, "score": round(s, 3)} for b, s in better[i]]})
                else:
                    kept.append(h)
            e["hooks"] = kept
        (out / p.name).write_text(json.dumps(d, indent=1, ensure_ascii=False))
    (config.RUNS / run / "roundtrip_report.json").write_text(json.dumps(
        {"model": model_name, "top_k": top_k, "hooks": len(texts), "dropped": len(report), "dropped_hooks": report}, indent=1, ensure_ascii=False))
    print(f"{len(texts)} hooks; dropped {len(report)} whose own entry was not in the top {top_k}; kept set in runs/{run}/filtered/")
