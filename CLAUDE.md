# Working in this repo

## What this is

A data pipeline for Torchfind, Rafi's in-browser documentation search inside an ARENA coding tutor. It produces "hooks": short learner-style phrases, embedded as vectors, that let a description such as "swap two axes" find `torch.transpose`. Generation happens here, offline. No LLM runs when a learner searches. README.md has the full picture; read it first.

Vocabulary: an **entry** is one operation (function and method forms folded). A **shard** is a file of up to 40 related entries, one API request. A **tier** sets an entry's hook budget. A **run** is a folder under `runs/`.

## Where things stand

Done (15 December 2026): the ARENA inventory, the section breakdown, docstring excerpts, all 36 generation inputs, a 48-entry pilot (`data/pilot/`), the full generation by all three models, the merge, a comparison of three mergers, the duplicate check and the export. README.md, "Full run result", has the numbers.

- Run `full`: generation by Sonnet, Opus and Fable, merged by Fable. `out/hooks.json` is exported from its `deduped/` folder: 7,437 hooks for 1,054 entries.
- Runs `full-merger-opus` and `full-merger-sonnet`: the same candidates merged by Opus and by Sonnet, for comparison only.
- The round-trip filter was run and its result is not used. `runs/full/filtered/` is what it produced.

Not done: joining the export to Torchfind's index and evaluating it there, and filling the 260 missing docstring excerpts.

`runs/` and `out/` are git-ignored, so they exist only on the machine that ran the batch. Batch results can be downloaded again until 13 January 2027 using the batch ids in `runs/<run>/state.json`.

## Environments

- `.venv` (Python 3.13, `pip install -e ".[dev]"`): tests and every command that calls the API. Run commands as `.venv/bin/python -m hooks ...`.
- `.venv-embed` (Python 3.11, `torch==2.2.2`, `numpy<2`, `transformers==4.57.6`, `sentence-transformers` 5.7.0): `roundtrip` and `dupes --near`. Rafi's machine is an Intel Mac, PyTorch has no Intel-Mac build after 2.2.2, and that build does not work with the embedding model on Python 3.12 or later.

Both are git-ignored. Rebuild them from the versions above if they are missing.

## Running the batch

This is how the full run was done; follow it for any new run. Rafi said cost was not a concern for the full run. For a new run, still show him `python -m hooks estimate` and the request counts before the first submit.

1. `python -m pytest -q` must pass.
2. Check `ANTHROPIC_API_KEY` is set (environment or `.env`). Never print it, commit it, or write it into any file other than `.env`.
3. `python -m hooks smoke --run full --model sonnet --shard torch-core-01`. This is one synchronous request. Read `runs/full/gen/sonnet/torch-core-01.json` and check the hooks look like those in `data/pilot/gen_sonnet.json`. If the request is rejected, fix `hooks/batch.py` against the current API docs before going further.
4. `python -m hooks submit-gen --run full`, then `python -m hooks status --run full --wait`.
5. `python -m hooks collect-gen --run full`. Anything listed under "redo" (errored, truncated at `max_tokens`, unparseable, missing entries) is resubmitted with `python -m hooks submit-gen --run full --missing-only`. Each collect downloads only batches it has not collected before.
   - Truncated at `max_tokens`: raise `GEN_MAX_TOKENS` in `hooks/config.py` before resubmitting. The ceiling includes thinking tokens, and the same request will run out again otherwise. Do not lower `SHARD_SIZE` in the middle of a run, because that changes shard ids.
   - The same entry missing twice: a third identical request is likely to skip it again. Request that entry alone, with the rest of its shard added to `neighbours`, splice it into the shard's output and record that in the file's `problems`. This was done by hand for Opus on `transformer-lens-01`; there is no command for it.
6. `python -m hooks submit-merge --run full`, wait, `python -m hooks collect-merge --run full`, same redo loop with `submit-merge --missing-only` (repeat `--merger` if the run uses one). To try another merger, copy `runs/full/gen` into a new run folder and run `submit-merge --run <new run> --merger <model id>` there.
7. `python -m hooks stats --run full` and `python -m hooks leaks --run full`. Report the per-model numbers to Rafi next to earlier runs' (README, "Pilot result" and "Full run result").
8. `python -m hooks dupes --run full`, then `python -m hooks export --run full --source deduped`. Add `--near hotchpotch/bekko-embedding-v1-a25m` to `dupes` (in `.venv-embed`) to list near-duplicate pairs. Do not export from `filtered/`.

Batch facts (from the docs on 15 December 2026): 50% off, most batches finish within an hour, a batch holds up to 100,000 requests or 256 MB, results can be downloaded for 29 days. Model ids and prices are in `hooks/config.py` and `hooks/report.py`; confirm them at https://platform.claude.com/docs/en/models/overview before a big run.

## Open questions to raise with Rafi, not to decide alone

- **Round-trip filter.** As designed it is not usable: at `--top-k 3` it dropped 69% of the full run's hooks, at the same rate whether one, two or three models had proposed them, and left 249 entries with none. It scores a hook against its sibling hooks, which are written to differ from one another. Whether to replace it with a different test is open. The embedding model used was `hotchpotch/bekko-embedding-v1-a25m`, the CLI default; nobody has confirmed that it is the model Torchfind ships.
- **Mirrored contrast hooks.** Pairs such as "key weights, not query weights" (`W_K`) and "query weights, not key weights" (`W_Q`) have cosine similarity near 0.99 under that model. `dupes --near` lists them and drops nothing. What to do about them is open: leave them, reword them, or handle them in Torchfind's ranking.
- **Twin ties.** 17 hook texts sit on the same operation in two libraries or classes (`numpy.log` and `torch.log`). `dupes` keeps them; `--drop-twins` removes them. Rafi has not said which he wants.
- **Joining to Torchfind.** Torchfind's index has about 9,500 PyTorch entries under their documentation names. Each exported entry lists `forms`; the join and the collapse of duplicate doc paths happen on the Torchfind side.
- **Evaluation.** Do not evaluate with queries written by the same models and prompt as the hooks. Torchfind has a 60-question set; hand-written or logged learner queries should extend it.
- **Docstrings.** 260 symbols have no excerpt, and the full run was generated without them. Running `python -m hooks docs` in an environment with ARENA's dependencies installed fills most of them, then `python -m hooks inputs` rebuilds the shards. Regenerating with the fuller inputs means a new run.

Settled on 15 December 2026: **who merges.** Rafi asked for the merge to be repeated with Opus and with Sonnet. All three mergers credit about 14% of their final set to Fable alone and about 88% to Fable in total, so Fable's lead is not self-preference, and the export uses the Fable merge.

## Conventions

- Tests are offline. Anything that calls the API goes through `batch.submit` or `batch.batch_results`, which the tests replace.
- `data/pilot/` is a record of what was run. Do not edit it.
- Prompts live in `prompts/`. A prompt change means a new run name, so results from different prompts never mix.
- `vendor/`, `runs/` and `out/` are git-ignored. Commit `out/` only if Rafi asks for the export to live in this repo.
- Changing tiers, shard size or folding rules changes entry ids and shard ids. Re-run `python -m hooks inputs` and start a new run afterwards.
- Rafi builds quickly with agentic tools. Do not estimate work in weeks of developer time.
- Typeset any maths in LaTeX (`$...$`).
