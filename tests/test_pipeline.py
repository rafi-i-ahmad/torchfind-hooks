"""Offline tests: nothing here touches the network or needs an API key."""
import json
import re

import pytest

from hooks import batch, config, dupes, inputs, parse, report, roundtrip
from hooks.docs import StaticResolver, excerpt


# ------------------------------------------------------------------ docs
@pytest.fixture
def fake_site(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .core import thing, Base\nfrom .sub import *\nimport pkg.core as c\nalias = thing\n")
    (pkg / "core.py").write_text(
        'from typing import overload\n'
        '@overload\ndef thing(x: int) -> int: ...\n'
        '@overload\ndef thing(x: str) -> str: ...\n'
        'def thing(x):\n    """Do the thing to x and return it unchanged."""\n    return x\n'
        'class Base:\n    """Base class."""\n'
        '    def run(self):\n        """Run the base behaviour from start to finish and report back."""\n'
        'class Late:\n    pass\n'
        'Late.__doc__ = (r"""Late bound docstring, """ + r"""built by concatenation.""")\n')
    (pkg / "sub" / "__init__.py").write_text("from .impl import Child\n")
    (pkg / "sub" / "impl.py").write_text(
        'from ..core import Base\nclass Child(Base):\n    __doc__ = r"""Child of Base with its own doc."""\n    def extra(self):\n        """Only on the child."""\n')
    return tmp_path


def test_static_resolver_follows_reexports_and_inheritance(fake_site):
    r = StaticResolver(fake_site)
    assert r.resolve("pkg.thing").startswith("Do the thing")  # re-export, overload stubs skipped
    assert r.resolve("pkg.alias").startswith("Do the thing")  # module-level alias
    assert r.resolve("pkg.Child").startswith("Child of Base")  # star import + class-body __doc__
    assert r.resolve("pkg.Child.run").startswith("Run the base")  # inherited across modules
    assert r.resolve("pkg.Child.extra") == "Only on the child."
    assert r.resolve("pkg.core.Late") == "Late bound docstring, built by concatenation."
    assert r.resolve("pkg.c.thing").startswith("Do the thing")  # import ... as
    assert r.resolve("pkg.nope") is None and r.resolve("other.thing") is None


def test_excerpt_drops_args_and_roles():
    doc = "gather(input, dim)\n\nGathers values, see :func:`torch.take`.\n\n.. math::\n   x = y\n\nArgs:\n    input: the tensor\n"
    e = excerpt(doc)
    assert "Args" not in e and "math" not in e and "torch.take" in e and ":func:" not in e


# ------------------------------------------------------------------ parse
SHARD = {"shard": "t-01", "neighbours": ["torch.take"],
         "entries": [{"id": "torch.gather", "forms": ["torch.gather", "torch.Tensor.gather"], "hook_budget": [2, 3]},
                     {"id": "torch.stack", "forms": ["torch.stack"], "hook_budget": [2, 3]}]}


def gen_out(tag):
    return {"entries": [{"id": e["id"], "hooks": [{"text": f"{tag} first idea for {e['id'].split('.')[-1][:2]}", "type": "intent"},
                                                  {"text": f"{tag} second idea.", "type": "weird"}],
                         "confusable_with": ["torch.take"]} for e in SHARD["entries"]]}


def test_extract_json_tolerates_fences_and_prose():
    assert parse.extract_json('```json\n{"entries": []}\n```') == {"entries": []}
    assert parse.extract_json('Here you go:\n{"entries": [1]} trailing words') == {"entries": [1]}
    with pytest.raises(ValueError):
        parse.extract_json("no json here")


def test_check_generation_cleans_and_reports():
    out = gen_out("a")
    out["entries"].append({"id": "torch.unknown", "hooks": []})
    out["entries"][0]["hooks"].append(dict(out["entries"][0]["hooks"][0]))  # duplicate
    cleaned, problems, missing = parse.check_generation(out, SHARD)
    assert [e["id"] for e in cleaned["entries"]] == ["torch.gather", "torch.stack"] and not missing
    assert len(cleaned["entries"][0]["hooks"]) == 2  # duplicate removed
    assert cleaned["entries"][0]["hooks"][1] == {"text": "a second idea", "type": "intent"}  # punctuation and bad type fixed
    assert any("not in the input" in p for p in problems)
    _, _, missing = parse.check_generation({"entries": out["entries"][:1]}, SHARD)
    assert missing == ["torch.stack"]


def test_name_leak_ignores_ordinary_words():
    e = {"id": "torch.cumsum", "forms": ["torch.cumsum", "torch.Tensor.cumsum"]}
    assert parse.name_leak(e, "like cumsum but backwards") and not parse.name_leak(e, "running total along a dimension")
    assert not parse.name_leak({"id": "torch.where", "forms": ["torch.where"]}, "pick values where a mask is true")


# ------------------------------------------------------------------ batch
def test_generation_requests_are_well_formed():
    shards = inputs.load_shards()
    reqs = batch.build_gen_requests(shards, config.MODELS)
    assert len(reqs) == len(shards) * len(config.MODELS)
    ids = [r["custom_id"] for r in reqs]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    r = reqs[0]
    assert set(r["params"]) == {"model", "max_tokens", "system", "messages"}
    payload = json.loads(r["params"]["messages"][0]["content"])
    assert set(payload) == {"entries", "neighbours"} and payload["entries"]
    seen = [e["id"] for s in shards for e in s["entries"]]
    assert len(seen) == len(set(seen))  # every entry is in exactly one shard
    for s in shards:
        assert not {e["id"] for e in s["entries"]} & set(s["neighbours"])


def test_blind_labels_are_a_stable_shuffle():
    a = batch.blind_labels("torch-core-01", ["sonnet", "opus", "fable"])
    assert a == batch.blind_labels("torch-core-01", ["fable", "sonnet", "opus"])
    assert sorted(a.values()) == ["fable", "opus", "sonnet"] and list(a) == ["A", "B", "C"]
    orders = {tuple(batch.blind_labels(f"shard-{i}", ["sonnet", "opus", "fable"]).values()) for i in range(40)}
    assert len(orders) > 1


def test_full_run_offline(tmp_path, monkeypatch):
    """submit -> collect -> merge -> stats -> export with the API replaced by canned replies."""
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "OUT", tmp_path / "out")
    monkeypatch.setattr(batch, "load_shards", lambda: [SHARD])
    monkeypatch.setattr(report, "load_shards", lambda: [SHARD])
    submitted = []
    monkeypatch.setattr(batch, "submit", lambda reqs, dry_run=None: submitted.append(reqs) or f"batch_{len(submitted)}")

    batch.submit_gen("t", ["sonnet", "opus", "fable"])
    gen_reqs = submitted[0]
    assert len(gen_reqs) == 3

    def gen_results(batch_id):
        for r in gen_reqs:
            key = r["custom_id"].split("-", 2)[1]
            tag = {"sonnet": "w1", "opus": "w2", "fable": "w3"}[key]
            yield r["custom_id"], True, "```json\n" + json.dumps(gen_out(tag)) + "\n```", "end_turn", {"input_tokens": 10, "output_tokens": 20}, ""
    monkeypatch.setattr(batch, "batch_results", gen_results)
    assert batch.collect_gen("t")["ok"] == 3

    batch.submit_merge("t")
    req = submitted[1][0]
    payload = json.loads(req["params"]["messages"][0]["content"])
    labels = json.loads((config.RUNS / "t" / "merge_labels.json").read_text())["t-01"]
    assert set(payload["candidates"]) == {"A", "B", "C"} == set(labels)
    content = req["params"]["messages"][0]["content"]
    assert not any(name in content for name in list(config.MODELS) + list(config.MODELS.values()))  # writer names are hidden

    def merge_results(batch_id):
        entries = []
        for e in SHARD["entries"]:
            entries.append({"id": e["id"], "confusable_with": ["torch.take"],
                            "hooks": [{"text": "shared idea", "type": "intent", "sources": ["A", "B", "C"]},
                                      {"text": "only one writer had this", "type": "contrast", "sources": ["B"], "edited": True},
                                      {"text": "third", "type": "maths", "sources": ["A"]}, {"text": "over budget", "type": "maths", "sources": ["C"]}],
                            "rejected": [{"text": "wrong", "source": "C", "reason": "incorrect", "note": "describes take"}]})
        yield req["custom_id"], True, json.dumps({"entries": entries}), "end_turn", {"input_tokens": 5, "output_tokens": 5}, ""
    monkeypatch.setattr(batch, "batch_results", merge_results)
    assert batch.collect_merge("t")["ok"] == 1

    merged = json.loads((config.RUNS / "t" / "merged" / "t-01.json").read_text())
    hooks = merged["entries"][0]["hooks"]
    assert len(hooks) == 3  # trimmed to the entry's budget
    assert set(hooks[0]["sources"]) == {"sonnet", "opus", "fable"} and hooks[1]["sources"] == [labels["B"]]
    assert merged["entries"][0]["rejected"][0]["source"] == labels["C"]

    st = report.stats("t")
    assert st["final_hooks"] == 6 and st["per_model"][labels["B"]]["only_it_proposed"] == 2
    assert st["per_model"][labels["C"]]["rejected"] == {"incorrect": 2}
    usage = json.loads((config.RUNS / "t" / "usage.json").read_text())
    assert usage["claude-opus-5-5"]["output_tokens"] == 20

    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "arena_sections.json").write_text(json.dumps({"section_order": ["0.0"], "sections": [
        {"section": "0.0", "title": "Prereqs", "symbols": {"torch.Tensor.gather": [3, 2], "torch.gather": [1, 0], "builtins.len": [5, 0]}}]}))
    report.export("t")
    out = json.loads((config.OUT / "hooks.json").read_text())
    assert out["entries"][0]["id"] == "torch.gather" and "sources" not in out["entries"][0]["hooks"][0]
    pri = json.loads((config.OUT / "section_priors.json").read_text())
    assert pri["sections"]["0.0"]["symbols"] == {"torch.gather": [4, 2]}  # forms folded, unindexed symbols dropped


def test_collect_flags_truncated_and_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(batch, "load_shards", lambda: [SHARD])
    monkeypatch.setattr(batch, "read_state", lambda run: {"gen": [{"id": "b1"}], "merge": []})

    def results(batch_id):
        yield "g-sonnet-t-01", True, json.dumps(gen_out("s")), "max_tokens", {}, ""
        yield "g-opus-t-01", True, json.dumps({"entries": gen_out("o")["entries"][:1]}), "end_turn", {}, ""
        yield "g-fable-t-01", False, "", None, {}, "errored"
    monkeypatch.setattr(batch, "batch_results", results)
    rep = batch.collect_gen("t")
    assert rep["ok"] == 0 and len(rep["redo"]) == 3


# ------------------------------------------------------------------ round trip
def test_roundtrip_catches_a_hook_that_sits_with_a_sibling():
    np = pytest.importorskip("numpy")
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    unit = lambda v: v / np.linalg.norm(v)
    vectors = [unit(a + 0.05 * b), unit(a + 0.1 * b), unit(a - 0.05 * b), unit(b + 0.05 * a), unit(b + 0.1 * a), unit(b - 0.02 * a)]
    owners = ["A", "A", "A", "B", "B", "A"]  # the last hook belongs to A but points along B
    ranks, better = roundtrip.rank_own_entry(np.stack(vectors), owners)
    assert ranks[:5] == [1, 1, 1, 1, 1] and ranks[5] == 2 and better[5][0][0] == "B"


# ------------------------------------------------------------------ duplicate check
def _dupe_entries():
    h = lambda *texts: [{"text": t, "type": "intent", "sources": ["fable"]} for t in texts]
    return [{"id": "numpy.log", "hooks": h("Natural logarithm of each element", "ln on an array")},
            {"id": "torch.log", "hooks": h("natural  logarithm of each element.", "ln on a tensor")},
            {"id": "numpy.add", "hooks": h("function form of the operator", "the + operator as a function")},
            {"id": "numpy.multiply", "hooks": h("function form of the operator", "the * operator as a function")},
            {"id": "torch.nn.functional.cosine_similarity", "hooks": h("cosine of the angle between two vectors")},
            {"id": "torch.cosine", "hooks": h("cosine of the angle between two vectors")}]


def test_duplicates_are_ties_for_twins_and_dropped_otherwise():
    groups = {g["text"].lower(): g for g in dupes.find_duplicates(_dupe_entries(), {"torch.cosine": ["torch.cosine_similarity"]})}
    assert len(groups) == 3  # "the + operator" and "the * operator" are different hooks
    assert groups["natural logarithm of each element"]["twins"]  # same final name; case, spacing and the full stop ignored
    assert not groups["function form of the operator"]["twins"]
    assert groups["cosine of the angle between two vectors"]["twins"]  # the shared name comes from a form


def test_dupes_writes_a_deduped_set_and_export_needs_a_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(dupes, "load_shards", lambda: [])
    merged = tmp_path / "runs" / "t" / "merged"
    merged.mkdir(parents=True)
    (merged / "t-01.json").write_text(json.dumps({"entries": [e | {"rejected": []} for e in _dupe_entries()]}))
    rep = dupes.main("t")
    kept = {e["id"]: [h["text"] for h in e["hooks"]] for e in json.loads((tmp_path / "runs" / "t" / "deduped" / "t-01.json").read_text())["entries"]}
    assert kept["numpy.add"] == ["the + operator as a function"] and len(kept["torch.log"]) == 2
    assert rep["dropped_hooks"] == 4 and len(rep["ties_kept"]) == 1  # without forms the cosine pair is not a twin
    assert len(json.loads((merged / "t-01.json").read_text())["entries"][2]["hooks"]) == 2  # merged/ is untouched
    assert dupes.main("t", drop_twins=True)["dropped_hooks"] == 6

    assert report.export_source("t").name == "deduped"
    (tmp_path / "runs" / "t" / "filtered").mkdir()
    with pytest.raises(SystemExit):
        report.export_source("t")
    assert report.export_source("t", source="deduped").name == "deduped" and report.export_source("t", filtered=False).name == "merged"


def test_near_duplicates_skip_exact_matches_and_same_entry_pairs():
    np = pytest.importorskip("numpy")
    entries = [{"id": "m.W_K", "hooks": [{"text": "key weights, not query weights"}, {"text": "keys"}]},
               {"id": "m.W_Q", "hooks": [{"text": "query weights, not key weights"}, {"text": "Keys"}]}]
    unit = lambda *v: np.array(v) / np.linalg.norm(v)
    vectors = np.stack([unit(1, 0.05), unit(0, 1), unit(1, 0.0), unit(0, 1)])
    pairs = dupes.near_duplicates(entries, vectors, 0.95)
    assert len(pairs) == 1 and {pairs[0]["a"]["id"], pairs[0]["b"]["id"]} == {"m.W_K", "m.W_Q"} and not pairs[0]["twins"]


def test_estimate_runs_on_real_inputs():
    e = report.estimate(["sonnet", "opus", "fable"])
    assert e["total_batch_usd"] > 0 and len(e["rows"]) == 4


# ------------------------------------------------------------------ the real pilot files
def test_pilot_outputs_pass_the_checks():
    """The three models' real replies from the pilot must go through the same checks a batch run uses."""
    pilot = config.ROOT / "data" / "pilot"
    shard = {"shard": "pilot", "neighbours": [], "entries": json.loads((pilot / "input.json").read_text())["entries"]}
    for key in config.MODELS:
        raw = (pilot / f"gen_{key}.json").read_text()
        cleaned, problems, missing = parse.check_generation(parse.extract_json(raw), shard)
        assert not missing and len(cleaned["entries"]) == len(shard["entries"]) and all(e["hooks"] for e in cleaned["entries"])
    merged = json.loads((pilot / "merged.json").read_text())
    labels = list(config.MODELS.values())
    cleaned, problems, missing = parse.check_merge({"entries": merged["entries"]}, shard, labels)
    assert not missing and sum(len(e["hooks"]) for e in cleaned["entries"]) == merged["final_hooks"]
