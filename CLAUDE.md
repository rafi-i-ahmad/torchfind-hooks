# Working in this repo

## What this is

A data pipeline for Torchfind, Rafi's in-browser documentation search inside an ARENA coding tutor. It produces "hooks": short learner-style phrases, embedded as vectors, that let a description such as "swap two axes" find `torch.transpose`. Generation happens here, offline. No LLM runs when a learner searches. README.md has the full picture; read it first.

Vocabulary: an **entry** is one operation (function and method forms folded). A **shard** is a file of up to 40 related entries, one API request. A **tier** sets an entry's hook budget. A **run** is a folder under `runs/`.

## Where things stand

Done: the ARENA inventory, the section breakdown, docstring excerpts, all 36 generation inputs, and a 48-entry pilot (`data/pilot/`).

Not done: the full generation and merge. This is the next job. The batch code has only been tested offline with canned replies, so the first live call may expose a mismatch with the API.

## Running the batch

Rafi has said cost is not a concern for this run and that he wants all three models plus a merge. Still show him `python -m hooks estimate` and the request counts before the first submit.

1. `python -m pytest -q` must pass.
2. Check `ANTHROPIC_API_KEY` is set (environment or `.env`). Never print it, commit it, or write it into any file other than `.env`.
3. `python -m hooks smoke --run full --model sonnet --shard torch-core-01`. This is one synchronous request. Read `runs/full/gen/sonnet/torch-core-01.json` and check the hooks look like those in `data/pilot/gen_sonnet.json`. If the request is rejected, fix `hooks/batch.py` against the current API docs before going further.
4. `python -m hooks submit-gen --run full`, then `python -m hooks status --run full --wait`.
5. `python -m hooks collect-gen --run full`. Anything listed under "redo" (errored, truncated at `max_tokens`, unparseable, missing entries) is resubmitted with `python -m hooks submit-gen --run full --missing-only`. If a shard is truncated twice, lower `SHARD_SIZE` in `hooks/config.py`, re-run `python -m hooks inputs`, and resubmit only the affected bucket with `--only`.
6. `python -m hooks submit-merge --run full`, wait, `python -m hooks collect-merge --run full`, same redo loop with `submit-merge --missing-only`.
7. `python -m hooks stats --run full` and `python -m hooks leaks --run full`. Report the per-model numbers to Rafi next to the pilot's (README, "Pilot result").
8. `python -m hooks roundtrip --run full --model <the embedding model Torchfind ships>`, then `python -m hooks export --run full`.

Batch facts (from the docs on 15 December 2026): 50% off, most batches finish within an hour, a batch holds up to 100,000 requests or 256 MB, results can be downloaded for 29 days. Model ids and prices are in `hooks/config.py` and `hooks/report.py`; confirm them at https://platform.claude.com/docs/en/models/overview before a big run.

## Open questions to raise with Rafi, not to decide alone

- **Who merges.** The pilot's merger was Fable, which also wrote one of the three sets, and it kept far more Fable-only hooks (70) than Sonnet-only (6) or Opus-only (8). `--merger claude-opus-5-5` gives a merger that judges two sets that are not its own. The round-trip filter is the neutral test either way.
- **Round-trip threshold.** `--top-k 3` is a first guess. Look at `runs/<run>/roundtrip_report.json` before trusting it.
- **Joining to Torchfind.** Torchfind's index has about 9,500 PyTorch entries under their documentation names. Each exported entry lists `forms`; the join and the collapse of duplicate doc paths happen on the Torchfind side.
- **Evaluation.** Do not evaluate with queries written by the same models and prompt as the hooks. Torchfind has a 60-question set; hand-written or logged learner queries should extend it.
- **Docstrings.** 260 symbols have no excerpt. Running `python -m hooks docs` in an environment with ARENA's dependencies installed fills most of them, then `python -m hooks inputs` rebuilds the shards. Do this before the batch if such an environment is at hand.

## Conventions

- Tests are offline. Anything that calls the API goes through `batch.submit` or `batch.batch_results`, which the tests replace.
- `data/pilot/` is a record of what was run. Do not edit it.
- Prompts live in `prompts/`. A prompt change means a new run name, so results from different prompts never mix.
- `vendor/`, `runs/` and `out/` are git-ignored. Commit `out/` only if Rafi asks for the export to live in this repo.
- Changing tiers, shard size or folding rules changes entry ids and shard ids. Re-run `python -m hooks inputs` and start a new run afterwards.
- Rafi builds quickly with agentic tools. Do not estimate work in weeks of developer time.
- Typeset any maths in LaTeX (`$...$`).
