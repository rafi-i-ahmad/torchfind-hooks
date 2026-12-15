"""Find a short docstring excerpt for every symbol in the inventory.

Three routes, tried in this order for each symbol:
  1. import    the library is installed: import it and read the docstring (best; use this in an ARENA env)
  2. torch     PyTorch attaches most docstrings in _torch_docs.py / _tensor_docs.py; read those tables
  3. static    walk the library's source under vendor/site without importing it, following re-exports

  python -m hooks docs      # writes data/docs.json
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import re
from pathlib import Path

from . import config

_SECTION = re.compile(
    r"\n\s*(Args|Arguments|Keyword args|Keyword Arguments|Example|Examples|Parameters|Returns|Raises|Shape|Note|See Also)\s*:{0,2}\s*\n(\s*-{3,}\s*\n)?")
_DIRECTIVE = re.compile(r"\n\s*\.\. (?:math|code-block|note|warning|testcode|doctest|function|deprecated)::")
_ROLE = re.compile(r":(?:func|meth|class|attr|ref|math|mod|obj|data|exc):`~?([^`<]+?)(?:\s*<[^>]+>)?`")


def excerpt(doc: str, limit: int = 520) -> str:
    """Signature line plus first paragraph, with RST roles flattened."""
    doc = re.sub(r"\{[a-z_]+\}", "", doc)
    doc = _SECTION.split(doc, maxsplit=1)[0]
    head = _DIRECTIVE.split(doc, maxsplit=1)[0]
    if len(head.strip()) >= 15:  # drop maths / code blocks that follow the opening sentence
        doc = head
    doc = _ROLE.sub(r"\1", doc)
    return re.sub(r"\s+", " ", doc).strip()[:limit]


def _const_str(node: ast.AST, min_len: int = 20) -> str | None:
    """String constants under a node, joined in source order (docstrings are often built by concatenation)."""
    found = [n for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    found.sort(key=lambda n: (n.lineno, n.col_offset))
    text = "".join(n.value for n in found)
    return text if len(text) >= min_len else None


def _best(docs) -> str | None:
    docs = [d for d in docs if d]
    return max(docs, key=len) if docs else None


def _class_doc(cls: ast.ClassDef) -> str | None:
    d = ast.get_docstring(cls)
    if d:
        return d
    for n in cls.body:  # `__doc__ = r"""...""" + ...` in the class body, as torch.nn.Conv2d does
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__doc__" for t in n.targets):
            return _const_str(n.value)
    return None


def _dotted(node: ast.AST) -> list[str] | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


def _stmts(body):
    """Statements of a module, looking inside if / try / with blocks but not into defs."""
    for n in body:
        yield n
        for field in ("body", "orelse", "finalbody"):
            sub = getattr(n, field, None)
            if isinstance(n, (ast.If, ast.Try, ast.With)) and sub:
                yield from _stmts(sub)
        if isinstance(n, ast.Try):
            for h in n.handlers:
                yield from _stmts(h.body)


class StaticResolver:
    """Resolve `pkg.mod.Class.method` to a docstring by reading source files only."""

    def __init__(self, site: Path):
        self.site = Path(site)
        self._trees: dict[Path, ast.Module | None] = {}

    def _module_file(self, parts: list[str]) -> Path | None:
        p = self.site.joinpath(*parts)
        for cand in (p / "__init__.py", p.with_suffix(".py"), p / "__init__.pyi", p.with_suffix(".pyi")):
            if cand.is_file():
                return cand
        return None

    def _split(self, parts: list[str]):
        for i in range(len(parts), 0, -1):
            f = self._module_file(parts[:i])
            if f:
                return f, parts[:i], parts[i:]
        return None, [], parts

    def _tree(self, f: Path) -> ast.Module | None:
        if f not in self._trees:
            try:
                self._trees[f] = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                self._trees[f] = None
        return self._trees[f]

    def resolve(self, qual: str, depth: int = 0) -> str | None:
        if depth > 8:
            return None
        f, mod, rest = self._split(qual.split("."))
        if f is None:
            return None
        tree = self._tree(f)
        if tree is None:
            return None
        if not rest:
            return ast.get_docstring(tree)
        return self._in_module(tree, mod, f, rest, depth)

    def _package(self, mod: list[str], f: Path) -> list[str]:
        return mod if f.name.startswith("__init__") else mod[:-1]

    def _in_module(self, tree: ast.Module, mod: list[str], f: Path, rest: list[str], depth: int) -> str | None:
        if depth > 8:
            return None
        name, tail = rest[0], rest[1:]
        defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name]
        if defs:
            if not tail:  # several defs with one name are @overload stubs plus the real one
                return _best([_class_doc(n) if isinstance(n, ast.ClassDef) else ast.get_docstring(n) for n in defs]) \
                    or self._doc_assignment(tree, name)
            cls = next((n for n in defs if isinstance(n, ast.ClassDef)), None)
            return self._in_class(cls, tree, mod, f, tail, depth) if cls else None
        stars = []
        for n in _stmts(tree.body):
            if isinstance(n, ast.ImportFrom):
                base = self._package(mod, f)
                if n.level:
                    base = base[: len(base) - (n.level - 1)] if n.level > 1 else base
                    target = base + (n.module.split(".") if n.module else [])
                else:
                    target = n.module.split(".") if n.module else []
                for a in n.names:
                    if a.name == "*":
                        stars.append(target)
                    elif (a.asname or a.name) == name and target + [a.name] != mod + [name]:
                        return self.resolve(".".join(target + [a.name] + tail), depth + 1)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname == name:
                        return self.resolve(".".join(a.name.split(".") + tail), depth + 1)
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                alias = _dotted(n.value)
                if alias and alias != [name]:
                    return self._in_module(tree, mod, f, alias + tail, depth + 1)
                if not tail and isinstance(n.value, ast.Call):
                    s = _const_str(n.value)  # e.g. det = _add_docstr(_linalg.linalg_det, r"""...""")
                    if s:
                        return s
        for target in stars:
            r = self.resolve(".".join(target + [name] + tail), depth + 1)
            if r:
                return r
        return None

    def _doc_assignment(self, tree: ast.Module, cls: str) -> str | None:
        """`Adam.__doc__ = r'''...'''` after the class body, as torch.optim does."""
        for n in tree.body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and t.attr == "__doc__" and isinstance(t.value, ast.Name) and t.value.id == cls:
                        return _const_str(n.value)
        return None

    def _in_class(self, cls: ast.ClassDef, tree, mod, f, tail, depth) -> str | None:
        name, more = tail[0], tail[1:]
        defs = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name]
        own = None
        if defs and more:
            inner = next((n for n in defs if isinstance(n, ast.ClassDef)), None)
            return self._in_class(inner, tree, mod, f, more, depth) if inner else None
        if defs:
            own = _best([_class_doc(n) if isinstance(n, ast.ClassDef) else ast.get_docstring(n) for n in defs])
        elif not more:
            for n in cls.body:  # detach = _C._add_docstr(_C.TensorBase.detach, r"""...""")
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                    own = _const_str(n.value)
        if own and len(own) >= 60:
            return own
        inherited = []
        if depth < 8:
            for b in cls.bases:
                parts = _dotted(b.value if isinstance(b, ast.Subscript) else b)
                if parts and parts != [cls.name]:
                    inherited.append(self._in_module(tree, mod, f, parts + tail, depth + 1))
        return _best([own] + inherited)


def torch_tables(site: Path) -> dict[str, str]:
    """Docstrings PyTorch registers with add_docstr / add_docstr_all, keyed by qualified name."""
    docs: dict[str, str] = {}
    f = site / "torch" / "_torch_docs.py"
    if f.is_file():
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "add_docstr" and len(n.args) >= 2:
                name, s = ast.unparse(n.args[0]), _const_str(n.args[1])
                if s and name.startswith("torch."):
                    docs[name] = s
    f = site / "torch" / "_tensor_docs.py"
    if f.is_file():
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "add_docstr_all"
                    and len(n.args) >= 2 and isinstance(n.args[0], ast.Constant)):
                s = _const_str(n.args[1])
                if s:
                    docs["torch.Tensor." + n.args[0].value] = s
    return docs


_IMPORT_OK: dict[str, bool] = {}


def by_import(qual: str) -> str | None:
    parts = qual.split(".")
    root = parts[0]
    if root not in _IMPORT_OK:
        try:
            _IMPORT_OK[root] = importlib.util.find_spec(root) is not None
        except (ImportError, ValueError):
            _IMPORT_OK[root] = False
    if not _IMPORT_OK[root]:
        return None
    try:
        obj = importlib.import_module(root)
        for i, p in enumerate(parts[1:], start=1):
            try:
                obj = getattr(obj, p)
            except AttributeError:
                obj = importlib.import_module(".".join(parts[: i + 1]))
        doc = inspect.getdoc(obj)
        # instances (floats, dtypes, modules without docs) inherit their type's docstring: not useful
        if doc and not inspect.isclass(obj) and not callable(obj) and not inspect.ismodule(obj) and not isinstance(obj, property):
            if doc == inspect.getdoc(type(obj)):
                return None
        return doc
    except Exception:
        _IMPORT_OK[root] = False
        return None


class DocFinder:
    def __init__(self, site: Path | None = None, use_import: bool = True):
        self.site = Path(site) if site else config.VENDOR / "site"
        self.use_import = use_import
        self.tables = torch_tables(self.site) if self.site.is_dir() else {}
        self.static = StaticResolver(self.site) if self.site.is_dir() else None

    def raw(self, qual: str) -> tuple[str | None, str]:
        if qual.startswith("builtins."):
            d = by_import(qual)
            return d, "import" if d else ""
        if self.use_import:
            d = by_import(qual)
            if d:
                return d, "import"
        if qual in self.tables:
            return self.tables[qual], "torch-table"
        if self.static:
            d = self.static.resolve(qual)
            if d:
                return d, "static"
        return None, ""

    def find(self, qual: str) -> dict:
        d, src = self.raw(qual)
        if not d:
            return {"doc": "", "source": ""}
        e = excerpt(d)
        m = re.search(r"See (torch\.[\w.]+)", e)
        if qual.startswith("torch.Tensor.") and m and len(e) < 160:
            d2, _ = self.raw(m.group(1).rstrip(".()"))
            if d2:
                e = e + " || " + excerpt(d2, 420)
        return {"doc": e, "source": src}


def main(use_import: bool = True) -> None:
    inv = json.loads((config.DATA / "arena_symbols.json").read_text())
    finder = DocFinder(use_import=use_import)
    out, by_src = {}, {}
    for q, e in inv["symbols"].items():
        if e["category"] == "arena-local":
            continue
        out[q] = finder.find(q)
        by_src[out[q]["source"] or "none"] = by_src.get(out[q]["source"] or "none", 0) + 1
    # canonical function forms that the inventory only has as Tensor methods (torch.sum for torch.Tensor.sum)
    for q in list(out):
        if q.startswith("torch.Tensor."):
            fn = "torch." + q.split(".")[-1]
            if fn not in out:
                d = finder.find(fn)
                if d["doc"]:
                    out[fn] = d
    (config.DATA / "docs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"symbols: {len(out)}; with a doc: {sum(1 for v in out.values() if v['doc'])}; by source: {by_src}")
