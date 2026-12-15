#!/usr/bin/env python3
"""Collate the library symbols used by the ARENA curriculum.

Statically parses every exercise set's solutions.py (and, separately, its support
files) and counts each library function, class, method and attribute used.

  python arena/extract_arena_symbols.py --repo ARENA_3.0 --out data/ --stubs vendor/site

How names are resolved, from most to least certain (the `resolution` column):
  import   the name is reached through an import alias (t.gather, F.softmax, einops.rearrange)
  typed    a method/attribute on a value whose type was inferred from an annotation,
           a constructor call, or a call known to return a Tensor (x.unsqueeze)
  by_name  a method/attribute on a value of unknown type whose name matches a known
           Tensor / nn.Module / TransformerLens attribute. A guess.
  by_name_ambiguous  as by_name, but the name is also a str/list/dict/set method.

Attribute sets come from installed libraries where importable, else from stub/source
files under --stubs (the folder `python -m hooks sources` fills: torch stubs, transformer_lens source).
Nothing in the ARENA repo is imported or executed.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import collections
import csv
import glob
import json
import os
import re
import sys

STDLIB = set(sys.stdlib_module_names)
BUILTIN_NAMES = {n for n in dir(builtins) if not n.startswith("_")}
BUILTIN_TYPE_ATTRS = {
    n for ty in (str, list, dict, set, tuple, int, float, bytes) for n in dir(ty) if not n.startswith("_")
}
JAXTYPING_DTYPES = {"Float", "Int", "Bool", "Shaped", "Num", "Inexact", "Integer", "Complex", "Real", "UInt", "Key"}
TENSOR_VALUED_ATTRS = {"T", "mT", "H", "mH", "real", "imag", "data", "grad"}
EINOPS_PATTERN_FUNCS = {
    "einops.rearrange", "einops.reduce", "einops.repeat", "einops.einsum", "einops.pack", "einops.unpack",
    "einops.layers.torch.Rearrange", "einops.layers.torch.Reduce", "torch.einsum", "numpy.einsum",
    "eindex.eindex",
}
TL_CANON = {
    "TransformerBridge": "transformer_lens.model_bridge.TransformerBridge",
    "ActivationCache": "transformer_lens.ActivationCache",
    "HookPoint": "transformer_lens.hook_points.HookPoint",
    "FactoredMatrix": "transformer_lens.FactoredMatrix",
    "HookedRootModule": "transformer_lens.HookedRootModule",
}
BUILTIN_ORDER = (("list", list), ("dict", dict), ("str", str), ("set", set), ("tuple", tuple))
HOOK_RE = re.compile(r"^(blocks\.\{?\w*\}?\.[\w.]+|[\w.]*hook_\w+)$")


# ----------------------------------------------------------------------------------------
# Attribute sets for receiver-type guesses
# ----------------------------------------------------------------------------------------
def _class_members(tree: ast.AST, class_name: str) -> tuple[set[str], set[str]]:
    """Return (all public member names, names of methods annotated as returning Tensor)."""
    members, returns_tensor = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(m.name)
                    if m.returns is not None and ast.unparse(m.returns).strip("'\"") == "Tensor":
                        returns_tensor.add(m.name)
                elif isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                    members.add(m.target.id)
                elif isinstance(m, ast.Assign):
                    members.update(t.id for t in m.targets if isinstance(t, ast.Name))
    return {m for m in members if not m.startswith("_")}, returns_tensor


def _parse(path: str) -> ast.AST | None:
    try:
        return ast.parse(open(path, encoding="utf-8").read())
    except (OSError, SyntaxError):
        return None


def load_attr_sets(stubs: str | None) -> dict:
    sets = {
        "tensor": set(), "tensor_returns_tensor": set(), "torch_fn_returns_tensor": set(),
        "module": set(), "ndarray": set(), "tl": {}, "source": {},
    }
    # numpy: import if available (pure introspection, cheap)
    try:
        import numpy as np

        sets["ndarray"] = {n for n in dir(np.ndarray) if not n.startswith("_")}
        sets["source"]["numpy"] = f"installed numpy {np.__version__}"
    except Exception:
        pass
    # torch: prefer the stub files (they carry return annotations); else introspect an install
    tw = os.path.join(stubs, "torch") if stubs else None
    if tw and os.path.isdir(tw):
        t1 = _parse(os.path.join(tw, "_C", "__init__.pyi"))
        t2 = _parse(os.path.join(tw, "_tensor.py"))
        t3 = _parse(os.path.join(tw, "_C", "_VariableFunctions.pyi"))
        t4 = _parse(os.path.join(tw, "nn", "modules", "module.py"))
        for tree, cls in ((t1, "TensorBase"), (t2, "Tensor")):
            if tree:
                mem, ret = _class_members(tree, cls)
                sets["tensor"] |= mem
                sets["tensor_returns_tensor"] |= ret
        if t3:
            for n in t3.body:
                if isinstance(n, ast.FunctionDef) and n.returns is not None and ast.unparse(n.returns) == "Tensor":
                    sets["torch_fn_returns_tensor"].add(n.name)
        if t4:
            sets["module"], _ = _class_members(t4, "Module")
        sets["source"]["torch"] = "stub files from the torch wheel"
    else:
        try:
            import torch

            sets["tensor"] = {n for n in dir(torch.Tensor) if not n.startswith("_")}
            sets["module"] = {n for n in dir(torch.nn.Module) if not n.startswith("_")}
            sets["source"]["torch"] = f"installed torch {torch.__version__} (no return-type info)"
        except Exception:
            sets["source"]["torch"] = "unavailable: Tensor methods will be unresolved"
    sets["tensor"] |= {"shape", "dtype", "device", "grad_fn", "layout"}
    # einops returns tensors in a torch codebase
    # transformer_lens: public classes -> members, from unpacked source
    tl = os.path.join(stubs, "transformer_lens") if stubs else None
    if tl and os.path.isdir(tl):
        classes: dict[str, tuple[set[str], list[str]]] = {}
        for f in glob.glob(os.path.join(tl, "**", "*.py"), recursive=True):
            tree = _parse(f)
            if not tree:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.ClassDef) and n.name not in classes:
                    mem, _ = _class_members(n, n.name)
                    bases = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in n.bases]
                    classes[n.name] = (mem, bases)

        def members(name: str, depth: int = 0) -> set[str]:
            if name not in classes or depth > 4:
                return set()
            mem, bases = classes[name]
            return set(mem).union(*(members(b, depth + 1) for b in bases)) if bases else set(mem)

        for cls in TL_CANON:
            sets["tl"][cls] = members(cls)
        sets["source"]["transformer_lens"] = "unpacked wheel source"
    return sets


# ----------------------------------------------------------------------------------------
# Per-file scan
# ----------------------------------------------------------------------------------------
class Scan(ast.NodeVisitor):
    def __init__(self, src: str, relpath: str, part: str, kind: str, local_modules: set[str], A: dict, out: dict):
        self.lines = src.splitlines()
        self.relpath, self.part, self.kind, self.A, self.out = relpath, part, kind, A, out
        self.local_modules = local_modules
        self.alias: dict[str, str] = {}
        self.call_funcs: set[int] = set()
        self.scopes: list[dict[str, str]] = [{}]
        self.class_bases: list[bool] = []  # is the enclosing class an nn.Module subclass?
        self.tree = ast.parse(src)
        self.fn_returns, self.self_attrs = {}, {}
        self._collect_imports()
        self.roots = {q.split(".")[0] for q in self.alias.values()}
        self._collect_local_types()
        self.parents: dict[int, ast.AST] = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call):
                self.call_funcs.add(id(n.func))
                self.parents[id(n.func)] = n

    # ---- imports and simple module-level aliases (Arr = np.ndarray)
    def _collect_imports(self):
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        self.alias[a.asname] = a.name
                    else:
                        root = a.name.split(".")[0]
                        self.alias[root] = root
            elif isinstance(n, ast.ImportFrom):
                mod = ("." * n.level) + (n.module or "")
                if n.level:
                    mod = "ARENA_LOCAL." + (n.module or "")
                for a in n.names:
                    if a.name != "*":
                        self.alias[a.asname or a.name] = f"{mod}.{a.name}".strip(".")
        for n in self.tree.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                q = self.qual(n.value)
                if q and q.split(".")[-1][:1].isupper():
                    self.alias[n.targets[0].id] = q

    def _collect_local_types(self):
        def put(d, k, t):
            if t is None:
                return
            d[k] = t if d.get(k, t) == t else None  # conflicting evidence -> unknown

        for n in ast.walk(self.tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                put(self.fn_returns, n.name, self.ann_type(n.returns))
            elif isinstance(n, ast.AnnAssign):
                t = n.target
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    put(self.self_attrs, t.attr, self.ann_type(n.annotation))
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        put(self.self_attrs, t.attr, self.infer(n.value))
        for n in ast.walk(self.tree):  # class-level annotations: `W_E: Float[Tensor, "d_vocab d_model"]`
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                        put(self.self_attrs, m.target.id, self.ann_type(m.annotation))

    def qual(self, node: ast.AST) -> str | None:
        """Qualified name of a pure Name/Attribute chain rooted in an import alias."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.alias:
            return ".".join([self.alias[node.id]] + parts[::-1])
        return None

    # ---- library classification
    def library(self, q: str) -> tuple[str, str]:
        root = q.split(".")[0]
        if root == "builtins":
            return "builtins", "builtins"
        if root == "ARENA_LOCAL" or root in self.local_modules or root.startswith("part") or root == "arena_lib":
            return "arena (course helpers)", "arena-local"
        if root in STDLIB:
            return root, "stdlib"
        return root, "third-party"

    # ---- recording
    def record(self, q: str, node: ast.AST, how: str, call: bool = False):
        lib, cat = self.library(q)
        e = self.out["symbols"].setdefault(
            q, {"library": lib, "category": cat, "uses": 0, "calls": 0, "support_uses": 0,
                "how": collections.Counter(), "parts": collections.Counter(), "examples": []})
        if self.kind == "solutions":
            e["uses"] += 1
            e["calls"] += int(call)
            e["how"][how] += 1
            e["parts"][self.part] += 1
            if len(e["examples"]) < 3:
                ln = getattr(node, "lineno", 0)
                text = self.lines[ln - 1].strip()[:160] if 0 < ln <= len(self.lines) else ""
                if text and all(text != x["code"] for x in e["examples"]):
                    e["examples"].append({"file": self.relpath, "line": ln, "code": text})
        else:
            e["support_uses"] += 1

    # ---- type inference (deliberately small)
    def lookup(self, name: str) -> str | None:
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        return None

    def ann_type(self, ann: ast.AST | None) -> str | None:
        if ann is None:
            return None
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return None
        found = []
        for n in ast.walk(ann):
            if isinstance(n, (ast.Name, ast.Attribute)):
                q = self.qual(n)
                if q:
                    found.append(q)
        if "torch.Tensor" in found:
            return "torch.Tensor"
        if "numpy.ndarray" in found:
            return "numpy.ndarray"
        q = self.qual(ann)
        if q and q.split(".")[-1][:1].isupper() and self.library(q)[1] == "third-party":
            return q
        return None

    def infer(self, node: ast.AST) -> str | None:
        A = self.A
        if isinstance(node, ast.Name):
            return self.lookup(node.id)
        if isinstance(node, ast.Call):
            f = node.func
            q = self.qual(f)
            if q:
                parts = q.split(".")
                last = parts[-1]
                if q.startswith("torch.") and len(parts) == 2 and last in A["torch_fn_returns_tensor"]:
                    return "torch.Tensor"
                if q.startswith("torch.nn.functional.") or q.startswith("torch.linalg."):
                    return "torch.Tensor"
                if q in ("einops.rearrange", "einops.reduce", "einops.repeat", "einops.einsum") and "torch" in self.roots:
                    return "torch.Tensor"
                if q in ("torch.nn.Parameter", "torch.nn.parameter.Parameter", "torch.Tensor"):
                    return "torch.Tensor"
                if self.library(q)[1] == "third-party":
                    if last[:1].isupper():
                        return q  # constructor
                    if len(parts) >= 2 and parts[-2][:1].isupper() and last in (
                            "from_pretrained", "boot", "boot_transformers", "from_config", "from_dict"):
                        return ".".join(parts[:-1])  # alternate constructor
                return None
            if isinstance(f, ast.Name) and f.id not in self.alias:
                return self.fn_returns.get(f.id)
            if isinstance(f, ast.Attribute):
                tv = self.infer(f.value)
                if tv == "torch.Tensor" and f.attr in A["tensor_returns_tensor"]:
                    return "torch.Tensor"
                if tv is None and isinstance(f.value, ast.Name) and f.value.id == "self":
                    return self.fn_returns.get(f.attr)
            return None
        if isinstance(node, ast.Subscript):
            tv = self.infer(node.value)
            return tv if tv in ("torch.Tensor", "numpy.ndarray") else None
        if isinstance(node, ast.BinOp):
            l, r = self.infer(node.left), self.infer(node.right)
            return "torch.Tensor" if "torch.Tensor" in (l, r) else ("numpy.ndarray" if "numpy.ndarray" in (l, r) else None)
        if isinstance(node, ast.UnaryOp):
            return self.infer(node.operand)
        if isinstance(node, ast.Compare):
            ts = [self.infer(x) for x in [node.left] + node.comparators]
            return "torch.Tensor" if "torch.Tensor" in ts else None
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return self.self_attrs.get(node.attr)
            tv = self.infer(node.value)
            if tv == "torch.Tensor" and node.attr in TENSOR_VALUED_ATTRS:
                return "torch.Tensor"
        return None

    def by_name(self, attr: str, node: ast.Attribute | None = None, call: bool = False) -> tuple[str, str] | None:
        A = self.A
        builtin_owner = next((n for n, ty in BUILTIN_ORDER if hasattr(ty, attr)), None)
        amb = "by_name_ambiguous" if builtin_owner else "by_name"
        if "torch" in self.roots and attr in A["tensor"]:
            if attr in ("values", "indices") and not call:
                return f"torch.return_types.{attr}", "by_name"  # field of the max/topk/sort result
            if builtin_owner and call and node is not None:
                parent = self.parents.get(id(node))
                args = parent.args if isinstance(parent, ast.Call) else []
                if attr in ("values", "items", "keys") and not args:
                    return f"builtins.dict.{attr}", "by_name_ambiguous"
                if attr == "split" and (not args or (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str))):
                    return "builtins.str.split", "by_name_ambiguous"
            return f"torch.Tensor.{attr}", amb
        if "numpy" in self.roots and attr in A["ndarray"] and not builtin_owner:
            return f"numpy.ndarray.{attr}", amb
        if "torch" in self.roots and attr in A["module"] and not builtin_owner:
            return f"torch.nn.Module.{attr}", amb
        if "transformer_lens" in self.roots and not builtin_owner:
            for cls in TL_CANON:
                if attr in A["tl"].get(cls, ()):
                    return f"{TL_CANON[cls]}.{attr}", amb
        if builtin_owner:
            return f"builtins.{builtin_owner}.{attr}", "by_name"
        return None

    # ---- visitors
    def visit_FunctionDef(self, node):
        scope = {}
        a = node.args
        for arg in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
            t = self.ann_type(arg.annotation)
            if t:
                scope[arg.arg] = t
        for d in node.decorator_list:
            self.visit(d)
        for arg in a.posonlyargs + a.args + a.kwonlyargs:
            if arg.annotation is not None:
                self.visit(arg.annotation)
        for d in a.defaults + [d for d in a.kw_defaults if d is not None]:
            self.visit(d)
        if node.returns is not None:
            self.visit(node.returns)
        self.scopes.append(scope)
        for s in node.body:
            self.visit(s)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        is_module = any((self.qual(b) or "").startswith("torch.nn.") for b in node.bases)
        self.class_bases.append(is_module)
        self.generic_visit(node)
        self.class_bases.pop()

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name):
            t = self.ann_type(node.annotation)
            if t:
                self.scopes[-1][node.target.id] = t
        self.generic_visit(node)

    def visit_Assign(self, node):
        t = self.infer(node.value)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                if t:
                    self.scopes[-1][tgt.id] = t
                else:
                    self.scopes[-1].pop(tgt.id, None)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and HOOK_RE.match(node.value) and self.kind == "solutions":
            key = re.sub(r"\.\d+\.", ".{layer}.", node.value)
            self.out["hook_names"][key][self.part] += 1

    def visit_Call(self, node):
        q = self.qual(node.func)
        if self.kind == "solutions" and q:
            if q in EINOPS_PATTERN_FUNCS:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        self.out["patterns"][(q, " ".join(arg.value.split()))][self.part] += 1
                        break
            if q.endswith("get_act_name") and node.args and isinstance(node.args[0], ast.Constant):
                self.out["hook_names"][f"get_act_name({node.args[0].value!r})"][self.part] += 1
        self.generic_visit(node)

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load):
            return
        call = id(node) in self.call_funcs
        if node.id in self.alias:
            self.record(self.alias[node.id], node, "import", call)
        elif node.id in BUILTIN_NAMES and self.lookup(node.id) is None:
            self.record(f"builtins.{node.id}", node, "import", call)

    def visit_Attribute(self, node):
        call = id(node) in self.call_funcs
        q = self.qual(node)
        if q:
            self.record(q, node, "import", call)
            return
        v, attr = node.value, node.attr
        if not attr.startswith("_"):
            if isinstance(v, ast.Name) and v.id == "self":
                if self.class_bases and self.class_bases[-1] and attr in self.A["module"]:
                    self.record(f"torch.nn.Module.{attr}", node, "typed", call)
            elif isinstance(v, (ast.Constant, ast.JoinedStr)) and (isinstance(v, ast.JoinedStr) or isinstance(v.value, str)):
                self.record(f"builtins.str.{attr}", node, "typed", call)
            else:
                tv = self.infer(v)
                if tv == "torch.Tensor" and attr in ("values", "indices") and not call:
                    self.record(f"torch.return_types.{attr}", node, "typed", call)  # field of a max/topk/sort result
                elif tv == "torch.Tensor" and attr in self.A["tensor"]:
                    self.record(f"torch.Tensor.{attr}", node, "typed", call)
                elif tv == "numpy.ndarray" and attr in self.A["ndarray"]:
                    self.record(f"numpy.ndarray.{attr}", node, "typed", call)
                elif tv and tv.startswith("torch.nn.") and attr in self.A["module"]:
                    self.record(f"torch.nn.Module.{attr}", node, "typed", call)
                elif tv and tv not in ("torch.Tensor", "numpy.ndarray"):
                    self.record(f"{tv}.{attr}", node, "typed", call)
                else:
                    g = self.by_name(attr, node, call)
                    if g:
                        self.record(g[0], node, g[1], call)
                    elif self.kind == "solutions":
                        u = self.out["unresolved"][attr]
                        u["uses"] += 1
                        u["calls"] += int(call)
                        u["parts"][self.part] += 1
                        if len(u["examples"]) < 2:
                            ln = node.lineno
                            u["examples"].append(f"{self.relpath}:{ln}: {self.lines[ln - 1].strip()[:140]}")
        self.visit(v)


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------
def part_label(part_dir: str) -> str:
    """'0.2 cnns' from the notebook name where there is one, else the folder name."""
    chap = re.search(r"chapter(\d+)", part_dir)
    nb = sorted(glob.glob(os.path.join(part_dir, "*_exercises.ipynb")))
    name = os.path.basename(part_dir)
    name = re.sub(r"^part\d+_", "", name)
    if nb:
        sec = os.path.basename(nb[0]).split("_")[0]
        return f"{sec} {name}"
    return f"{chap.group(1) if chap else '?'}.x {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stubs", default=None)
    args = ap.parse_args()
    A = load_attr_sets(args.stubs)
    out = {
        "symbols": {},
        "patterns": collections.defaultdict(collections.Counter),
        "hook_names": collections.defaultdict(collections.Counter),
        "unresolved": collections.defaultdict(lambda: {"uses": 0, "calls": 0, "parts": collections.Counter(), "examples": []}),
    }
    part_dirs = sorted(d for d in glob.glob(os.path.join(args.repo, "chapter*", "exercises", "*")) if os.path.isdir(d))
    scanned, failed, part_order = [], [], []
    for pd in part_dirs:
        if not os.path.exists(os.path.join(pd, "solutions.py")):
            continue
        label = part_label(pd)
        part_order.append(label)
        ex_dir = os.path.dirname(pd)
        local_modules = {os.path.splitext(n)[0] for n in os.listdir(ex_dir)} | {os.path.splitext(n)[0] for n in os.listdir(pd)}
        for f in sorted(glob.glob(os.path.join(pd, "**", "*.py"), recursive=True)):
            kind = "solutions" if os.path.basename(f) == "solutions.py" and os.path.dirname(f) == pd else "support"
            rel = os.path.relpath(f, args.repo)
            try:
                src = open(f, encoding="utf-8").read()
                Scan(src, rel, label, kind, local_modules, A, out).visit_all()
                scanned.append((rel, kind, src.count("\n") + 1))
            except SyntaxError as e:
                failed.append((rel, str(e)))
    part_order.sort(key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"[.\s]", s)[:2]])
    os.makedirs(args.out, exist_ok=True)
    write_outputs(out, A, part_order, scanned, failed, args.out)


def _visit_all(self):
    self.visit(self.tree)


Scan.visit_all = _visit_all


def kind_of(q: str, e: dict) -> str:
    last = q.split(".")[-1]
    if last[:1].isupper():
        return "class/type"
    if e["calls"] > 0:
        return "method" if any(p[:1].isupper() for p in q.split(".")[1:-1]) else "function"
    return "attribute" if any(p[:1].isupper() for p in q.split(".")[1:-1]) else "module/attribute"


def write_outputs(out, A, part_order, scanned, failed, outdir):
    syms = {q: e for q, e in out["symbols"].items() if e["uses"] > 0}
    chapters = sorted({p.split(".")[0] for p in part_order})
    lib_tot = collections.Counter()
    for q, e in syms.items():
        lib_tot[e["library"]] += e["uses"]
    rank = {p: i for i, p in enumerate(part_order)}
    rows = []
    for q, e in syms.items():
        how = e["how"].most_common(1)[0][0]
        first = min(e["parts"], key=lambda p: rank.get(p, 999))
        ch = collections.Counter()
        for p, c in e["parts"].items():
            ch[p.split(".")[0]] += c
        ex = e["examples"][0] if e["examples"] else {"file": "", "line": "", "code": ""}
        rows.append({
            "library": e["library"], "category": e["category"], "symbol": q, "kind": kind_of(q, e),
            "uses": e["uses"], "calls": e["calls"], "n_parts": len(e["parts"]), "first_part": first,
            **{f"ch{c}": ch.get(c, 0) for c in chapters},
            "resolution": how, "resolution_share": round(e["how"][how] / e["uses"], 2),
            "support_uses": e["support_uses"],
            "example": f"{ex['file']}:{ex['line']}: {ex['code']}" if ex["code"] else "",
        })
    cat_order = {"third-party": 0, "arena-local": 1, "stdlib": 2, "builtins": 3}
    rows.sort(key=lambda r: (cat_order[r["category"]], -lib_tot[r["library"]], r["library"], -r["uses"], r["symbol"]))
    with open(os.path.join(outdir, "arena_symbols.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    libs = collections.defaultdict(lambda: {"uses": 0, "symbols": 0, "parts": set(), "category": ""})
    for q, e in syms.items():
        L = libs[e["library"]]
        L["uses"] += e["uses"]
        L["symbols"] += 1
        L["parts"].update(e["parts"])
        L["category"] = e["category"]
    lib_rows = sorted(
        ({"library": k, "category": v["category"], "uses": v["uses"], "distinct_symbols": v["symbols"],
          "n_parts": len(v["parts"]), "first_part": min(v["parts"], key=lambda p: rank.get(p, 999)),
          "chapters": " ".join(sorted({p.split('.')[0] for p in v["parts"]}))} for k, v in libs.items()),
        key=lambda r: (cat_order[r["category"]], -r["uses"]))
    with open(os.path.join(outdir, "arena_libraries.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lib_rows[0].keys()))
        w.writeheader()
        w.writerows(lib_rows)

    pat_rows = sorted(
        ({"function": k[0], "pattern": k[1], "uses": sum(v.values()), "n_parts": len(v),
          "parts": "; ".join(sorted(v, key=lambda p: rank.get(p, 999)))} for k, v in out["patterns"].items()),
        key=lambda r: (r["function"], -r["uses"], r["pattern"]))
    with open(os.path.join(outdir, "arena_einops_patterns.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["function", "pattern", "uses", "n_parts", "parts"])
        w.writeheader()
        w.writerows(pat_rows)

    detail = {
        "attribute_set_sources": A["source"],
        "parts": part_order,
        "files_scanned": [{"file": f, "kind": k, "lines": n} for f, k, n in scanned],
        "files_failed": [{"file": f, "error": err} for f, err in failed],
        "symbols": {q: {"library": e["library"], "category": e["category"], "uses": e["uses"], "calls": e["calls"],
                        "resolution": dict(e["how"]), "parts": dict(e["parts"]), "examples": e["examples"]}
                    for q, e in sorted(syms.items(), key=lambda kv: -kv[1]["uses"])},
        "einops_and_einsum_patterns": pat_rows,
        "hook_names": sorted(({"name": k, "uses": sum(v.values()), "parts": sorted(v)} for k, v in out["hook_names"].items()),
                             key=lambda r: -r["uses"]),
        "unresolved_attributes": sorted(({"attr": k, "uses": v["uses"], "calls": v["calls"], "n_parts": len(v["parts"]),
                                          "examples": v["examples"]} for k, v in out["unresolved"].items()),
                                        key=lambda r: -r["uses"]),
    }
    with open(os.path.join(outdir, "arena_symbols.json"), "w", encoding="utf-8") as fh:
        json.dump(detail, fh, indent=1)

    print(f"files scanned: {len(scanned)} ({sum(1 for s in scanned if s[1] == 'solutions')} solutions.py, "
          f"{sum(n for _, k, n in scanned if k == 'solutions')} lines); failed: {len(failed)}")
    for f, err in failed:
        print("  FAILED", f, err)
    print(f"symbols: {len(rows)}; libraries: {len(lib_rows)}; patterns: {len(pat_rows)}; "
          f"hook names: {len(detail['hook_names'])}; unresolved attrs: {len(detail['unresolved_attributes'])}")


if __name__ == "__main__":
    main()
