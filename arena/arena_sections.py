#!/usr/bin/env python3
"""Per-section, per-subsection and per-exercise breakdown of the symbols ARENA uses.

Reads the curriculum's master files (infrastructure/chapters/**/master_X_Y.py), which hold
each exercise set's headings, exercise ratings and code in one place, and rebuilds the code
that goes into solutions.py while remembering, for every line:

  section      e.g. "0.0 prereqs"
  subsection   the numbered part, e.g. "2 Einops, Einsum & Tensor Manipulation"
  heading      the nearest "##" heading
  exercise     the "### Exercise - ..." it belongs to, with its Difficulty / Importance
  in_solution  whether the line sits inside a "# SOLUTION ... # END SOLUTION" block,
               i.e. code the learner has to write rather than code they are given

Symbols are resolved by extract_arena_symbols.py (same folder), so names and the
`resolution` caveats are identical to arena_symbols.csv.

  python arena/arena_sections.py --repo ARENA_3.0 --out data/ --stubs vendor/site
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_arena_symbols as X  # noqa: E402

NUM_H1 = re.compile(r"^(\d)️?⃣\s*(.+)$")
HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
EXERCISE = re.compile(r"^Exercises?\s*(?:\(.*?\))?\s*[-:–]\s*(.+)$", re.I)


def py_allowed(filters: list[str]) -> bool:
    """Does a cell / block with these filters end up in solutions.py?"""
    if not filters:
        return True
    neg = [f[1:] for f in filters if f.startswith("~")]
    pos = [f for f in filters if not f.startswith("~")]
    if "" in neg or "py" in neg:
        return False
    return ("py" in pos) if pos else True


def parse_filters(text: str) -> list[str]:
    return [x.strip() for x in text.strip().strip("[]").split(",") if x.strip()]


def parse_master(path: str):
    cells, cur = [], None
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line.startswith("# ! CELL TYPE:"):
            cur = {"type": line.split(":", 1)[1].strip(), "filters": [], "tags": "", "lines": []}
            cells.append(cur)
        elif cur is not None and not cur["lines"] and line.startswith("# ! FILTERS:"):
            cur["filters"] = parse_filters(line.split(":", 1)[1])
        elif cur is not None and not cur["lines"] and line.startswith("# ! TAGS:"):
            cur["tags"] = line.split(":", 1)[1].strip()
        elif cur is not None:
            cur["lines"].append(line)
    return cells


def build_source(cells):
    """Return (source text, per-line metadata, section title, exercise list)."""
    src, meta = [], []
    title = None
    sub_order, sub_label, numbered_seen = 0, "0 Setup", False
    h2, exercise = "", None
    exercises = []  # {subsection, heading, name, difficulty, importance}
    pending = None  # exercise still waiting for its Difficulty / Importance lines
    for cell in cells:
        if cell["type"] == "markdown":
            fence = False
            for raw in cell["lines"]:
                line = raw.strip()
                if line.startswith("```") or line.startswith("> ```"):
                    fence = not fence
                m = re.search(r"\b(Difficulty|Importance):\s*(\d)", line)
                if m and pending is not None:
                    pending[m.group(1).lower()] = int(m.group(2))
                if fence:
                    continue
                h = HEADING.match(raw)
                if not h:
                    continue
                level, text = len(h.group(1)), h.group(2).strip()
                if level == 1:
                    n = NUM_H1.match(text)
                    if n:
                        numbered_seen = True
                        sub_order += 1
                        sub_label = f"{n.group(1)} {n.group(2).strip()}"
                    elif title is None and re.match(r"^\[[\d.]+\]", text):
                        title = re.sub(r"^\[[\d.]+\]\s*[-–]?\s*", "", text)
                        continue
                    elif numbered_seen:
                        sub_order += 1
                        sub_label = re.sub(r"^[^\w]+", "", text) or text
                    else:
                        continue  # "Introduction" etc. before the first numbered part
                    h2, exercise, pending = "", None, None
                elif level == 2:
                    h2, exercise, pending = text, None, None
                elif level == 3:
                    e = EXERCISE.match(text)
                    if e:
                        name = e.group(1).strip().replace("`", "")
                        pending = {"subsection": sub_label, "heading": h2, "name": name,
                                   "difficulty": None, "importance": None}
                        exercises.append(pending)
                        exercise = pending
                    else:
                        exercise, pending = None, None
            continue
        if cell["type"] != "code" or not py_allowed(cell["filters"]):
            continue
        pending = None
        in_sol = in_ex = False
        inline_ok = True
        for raw in cell["lines"]:
            s = raw.strip()
            if s == "# SOLUTION":
                in_sol = True
            elif s == "# END SOLUTION":
                in_sol = False
            elif s == "# EXERCISE":
                in_ex = True
            elif s == "# END EXERCISE":
                in_ex = False
            elif s in ("# HIDE", "# END HIDE"):
                pass
            elif s.startswith("# FILTERS:"):
                inline_ok = py_allowed(parse_filters(s.split(":", 1)[1]))
            elif s == "# END FILTERS":
                inline_ok = True
            elif in_ex or not inline_ok or s.startswith(("%", "!")):
                pass
            else:
                src.append(raw)
                meta.append((sub_order, sub_label, h2, exercise["name"] if exercise else "", in_sol))
                continue
        src.append("")
        meta.append((sub_order, sub_label, h2, exercise["name"] if exercise else "", False))
    return "\n".join(src), meta, title or "", exercises


class PlaceScan(X.Scan):
    def __init__(self, src, relpath, part, local_modules, A, out, meta, places, pattern_places):
        self.meta, self.places, self.pattern_places = meta, places, pattern_places
        super().__init__(src, relpath, part, "solutions", local_modules, A, out)

    def _where(self, node):
        ln = getattr(node, "lineno", 0)
        return self.meta[ln - 1] if 0 < ln <= len(self.meta) else None

    def record(self, q, node, how, call=False):
        super().record(q, node, how, call)
        m = self._where(node)
        if m is None:
            return
        e = self.places[(self.part,) + m[:4]].setdefault(q, [0, 0, 0])
        e[0] += 1
        e[1] += int(call)
        e[2] += int(m[4])

    def visit_Call(self, node):
        q = self.qual(node.func)
        if q in X.EINOPS_PATTERN_FUNCS:
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    m = self._where(node)
                    if m is not None:
                        e = self.pattern_places[(self.part,) + m[:4] + (q, " ".join(arg.value.split()))]
                        e[0] += 1
                        e[1] += int(m[4])
                    break
        super().visit_Call(node)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stubs", default=None)
    ap.add_argument("--check", default=None, help="optional path for a per-section totals file")
    args = ap.parse_args()
    A = X.load_attr_sets(args.stubs)
    masters = {}
    for f in glob.glob(os.path.join(args.repo, "infrastructure", "chapters", "**", "master_*.py"), recursive=True):
        masters[os.path.basename(f)[len("master_"):-3].replace("_", ".")] = f
    out = {"symbols": {}, "patterns": collections.defaultdict(collections.Counter),
           "hook_names": collections.defaultdict(collections.Counter),
           "unresolved": collections.defaultdict(lambda: {"uses": 0, "calls": 0, "parts": collections.Counter(), "examples": []})}
    places = collections.defaultdict(dict)
    pattern_places = collections.defaultdict(lambda: [0, 0])
    sections, skipped = [], []
    part_dirs = sorted(d for d in glob.glob(os.path.join(args.repo, "chapter*", "exercises", "*")) if os.path.isdir(d))
    for pd in part_dirs:
        if not os.path.exists(os.path.join(pd, "solutions.py")):
            continue
        label = X.part_label(pd)
        sec_id = label.split()[0]
        if sec_id not in masters:
            skipped.append((label, "no master file"))
            continue
        src, meta, title, exercises = build_source(parse_master(masters[sec_id]))
        ex_dir = os.path.dirname(pd)
        local_modules = {os.path.splitext(n)[0] for n in os.listdir(ex_dir)} | {os.path.splitext(n)[0] for n in os.listdir(pd)}
        try:
            PlaceScan(src, os.path.relpath(masters[sec_id], args.repo), label, local_modules, A, out, meta, places,
                      pattern_places).visit_all()
        except SyntaxError as e:
            skipped.append((label, f"rebuilt code did not parse: {e}"))
            continue
        sections.append({"id": sec_id, "label": label, "title": title, "exercises": exercises,
                         "code_lines": sum(1 for ln in src.split("\n") if ln.strip()),
                         "solution_lines": sum(1 for ln, m in zip(src.split("\n"), meta) if ln.strip() and m[4])})
    order = lambda s: [int(x) for x in s["id"].split(".")]
    sections.sort(key=order)
    rank = {s["label"]: i for i, s in enumerate(sections)}
    ex_meta = {(s["label"], e["subsection"], e["heading"], e["name"]): e for s in sections for e in s["exercises"]}
    title_of = {s["label"]: s["title"] for s in sections}

    def libcat(q):
        e = out["symbols"].get(q)
        return (e["library"], e["category"]) if e else ("", "")

    # ---- long table: one row per (place, symbol)
    first_seen: dict[str, str] = {}
    rows = []
    for key in sorted(places, key=lambda k: (rank[k[0]], k[1], k[3], k[4])):
        part, sub_order, sub, h2, ex = key
        em = ex_meta.get((part, sub, h2, ex), {})
        for q, (uses, calls, sol) in sorted(places[key].items(), key=lambda kv: -kv[1][0]):
            lib, cat = libcat(q)
            first_seen.setdefault(q, part)
            rows.append({"section": part.split()[0], "section_title": title_of[part], "subsection": sub, "heading": h2,
                         "exercise": ex, "difficulty": em.get("difficulty", ""), "importance": em.get("importance", ""),
                         "library": lib, "category": cat, "symbol": q, "uses": uses, "calls": calls,
                         "solution_uses": sol, "new_in_section": int(first_seen[q] == part)})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "arena_symbols_by_section.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    prow = []
    for key in sorted(pattern_places, key=lambda k: (rank[k[0]], k[1], k[3], k[4])):
        part, sub_order, sub, h2, ex, fn, pat = key
        uses, sol = pattern_places[key]
        prow.append({"section": part.split()[0], "section_title": title_of[part], "subsection": sub, "heading": h2,
                     "exercise": ex, "function": fn, "pattern": pat, "uses": uses, "solution_uses": sol})
    with open(os.path.join(args.out, "arena_einops_patterns_by_section.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0].keys()))
        w.writeheader()
        w.writerows(prow)

    # ---- nested profile for the app: section -> subsection -> symbols, plus exercises
    prof = []
    for s in sections:
        part = s["label"]
        subs = collections.OrderedDict()
        sec_syms = collections.defaultdict(lambda: [0, 0])
        libs = collections.Counter()
        for key in sorted((k for k in places if k[0] == part), key=lambda k: (k[1], k[3], k[4])):
            _, sub_order, sub, h2, ex = key
            S = subs.setdefault(sub, {"subsection": sub, "symbols": collections.defaultdict(lambda: [0, 0]), "exercises": collections.OrderedDict()})
            for q, (uses, calls, sol) in places[key].items():
                lib, cat = libcat(q)
                if cat == "arena-local":
                    continue
                S["symbols"][q][0] += uses
                S["symbols"][q][1] += sol
                sec_syms[q][0] += uses
                sec_syms[q][1] += sol
                libs[lib] += uses
                if ex:
                    em = ex_meta.get((part, sub, h2, ex), {})
                    E = S["exercises"].setdefault((h2, ex), {"exercise": ex, "heading": h2, "difficulty": em.get("difficulty"),
                                                              "importance": em.get("importance"), "symbols": {}})
                    E["symbols"][q] = [uses, sol]
        prof.append({
            "section": s["id"], "label": part, "title": s["title"],
            "libraries": dict(libs.most_common()),
            "symbols": {q: v for q, v in sorted(sec_syms.items(), key=lambda kv: -kv[1][0])},
            "new_symbols": sorted(q for q in sec_syms if first_seen.get(q) == part),
            "subsections": [{"subsection": v["subsection"],
                             "symbols": {q: c for q, c in sorted(v["symbols"].items(), key=lambda kv: -kv[1][0])},
                             "exercises": list(v["exercises"].values())} for v in subs.values()],
        })
    with open(os.path.join(args.out, "arena_sections.json"), "w", encoding="utf-8") as fh:
        json.dump({"note": "symbol values are [uses, solution_uses]; solution_uses counts uses inside # SOLUTION blocks",
                   "section_order": [s["id"] for s in sections], "sections": prof}, fh, indent=1)

    print(f"sections: {len(sections)}; skipped: {skipped}")
    print(f"rows: {len(rows)}; pattern rows: {len(prow)}; exercises: {sum(len(s['exercises']) for s in sections)}; "
          f"subsections: {len({(k[0], k[2]) for k in places})}")
    totals = collections.Counter()
    for key, d in places.items():
        for q, (uses, calls, sol) in d.items():
            totals[key[0]] += uses
    if args.check:
        json.dump({"per_section_total_uses": dict(totals),
                   "per_section_lines": {s["label"]: [s["code_lines"], s["solution_lines"]] for s in sections}},
                  open(args.check, "w"), indent=1)


if __name__ == "__main__":
    main()
