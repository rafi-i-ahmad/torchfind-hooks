# torchfind-hooks

Search hooks for [Torchfind](https://torchfind.rafi-ai.chatgpt.site), the in-browser docs search for an ARENA coding tutor.

A learner who has forgotten a function's name types a description ("repeat along a dimension without copying memory"). Docstrings rarely use those words, so the search misses. This repo builds the fix offline: for every library symbol the ARENA curriculum uses, three Claude models write short learner-style phrases ("hooks"), a fourth pass merges them, and an embedding filter drops any hook that does not find its own symbol. Nothing generative runs when a learner searches.

```mermaid
flowchart LR
    A[ARENA repo] --> B[symbol inventory<br/>by section and exercise]
    L[library sources<br/>or installed libraries] --> D[docstring excerpts]
    B --> I[entries in shards<br/>data/inputs]
    D --> I
    I --> G[generate<br/>Sonnet, Opus, Fable<br/>Batch API]
    G --> M[merge blind<br/>Batch API]
    M --> R[round-trip filter<br/>embedding model]
    R --> X[out/hooks.json<br/>out/section_priors.json]
```

## Status

| Step | State |
|---|---|
| Symbol inventory and section breakdown (`data/arena_*.{csv,json}`) | done, reproducible from this repo |
| Docstring excerpts (`data/docs.json`) | done: 830 of 1,090 symbols have one |
| Generation inputs (`data/inputs/`) | done: 1,054 entries in 36 shards |
| Pilot on sections 0.0 and 0.1 (`data/pilot/`) | done: 48 entries, 3 models, merged |
| Full generation and merge | **not run**: needs an API key (`python -m hooks submit-gen`) |
| Round-trip filter and export | code written and unit-tested; not run on real embeddings |

The Batch API code is written against the Anthropic Python SDK's signatures (checked on 2.21.0) and tested offline with canned replies. It has not been run against the live API yet. Run `smoke` on one shard first.

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest -q                      # offline, no key needed
cp .env.example .env                     # put ANTHROPIC_API_KEY in it; .env is git-ignored

python -m hooks estimate                 # rough tokens and cost for the full run
python -m hooks smoke --run full --model sonnet --shard torch-core-01   # one synchronous request, full price

python -m hooks submit-gen --run full    # 36 shards x 3 models = 108 requests, one batch
python -m hooks status --run full --wait
python -m hooks collect-gen --run full   # then `submit-gen --run full --missing-only` if anything needs redoing

python -m hooks submit-merge --run full  # 36 requests; writers are shown as A/B/C in a shuffled order
python -m hooks status --run full --wait
python -m hooks collect-merge --run full

python -m hooks stats --run full         # what each model contributed
pip install -e ".[embed]"
python -m hooks roundtrip --run full --model hotchpotch/bekko-embedding-v1-a25m
python -m hooks export --run full        # out/hooks.json, out/section_priors.json
```

`--only torch-core numpy` restricts any submit command to shards with those prefixes. `--merger claude-opus-5-5` changes the merging model.

## Cost

`python -m hooks estimate` prints about **$67 at batch prices** for everything (generation about $31, merge about $37). That figure assumes 2.5 characters per token, the midpoint of each entry's hook budget, and one thinking token per visible output token. The last assumption is a guess, so treat the total as accurate to within a factor of two. `runs/<run>/usage.json` records the real token counts as results are collected.

## What is in `data/`

| File | Contents |
|---|---|
| `arena_symbols.csv`, `arena_symbols.json` | Every library symbol in ARENA's 38 solution files: uses, calls, sections, how the name was resolved, example lines |
| `arena_symbols_by_section.csv` | One row per symbol per exercise: section, subsection, exercise, difficulty, importance, `solution_uses` (inside a `# SOLUTION` block, so the learner writes it), `new_in_section` |
| `arena_sections.json` | The same, nested section → subsection → exercise, for the app |
| `arena_einops_patterns_by_section.csv` | Every einops pattern string and where it is used |
| `docs.json` | Docstring excerpt per symbol and where it came from (`import`, `torch-table`, `static`) |
| `inputs/<shard>.json` | Generation inputs. `inputs/index.json` summarises them |
| `pilot/` | Input, the three models' raw hooks, and the merged result for sections 0.0 and 0.1 |

Derived from [callummcdougall/ARENA_3.0](https://github.com/callummcdougall/ARENA_3.0) at commit `5b81520` (15 December 2026). `arena_examples` are single lines quoted from its solutions; check ARENA's licence before making this repo public.

### Entries, tiers and shards

An entry is one operation. `torch.sum` and `torch.Tensor.sum` are one entry with two `forms`, because a search result should be one card. Each entry has a hook budget set by its tier:

| Tier | Which entries | Hooks | Entries |
|---|---|---|---|
| 1 | core library (torch, numpy, einops, jaxtyping, transformer_lens) and written by the learner | 8 to 12 | 309 |
| 2 | core library in given code only, or another library the learner writes | 5 to 8 | 338 |
| 3 | everything else, including Python builtins and stdlib | 3 to 5 | 407 |

Shards hold up to 40 related entries, ordered by where the curriculum introduces them. Each request also lists the ids of its bucket's other entries as `neighbours`, so a hook is not written for one symbol when it fits another better. 24 TransformerLens activation names (`blocks.{layer}.hook_resid_pre` and so on) are entries too.

## Pilot result

Sections 0.0 and 0.1, 48 entries, same prompt to each model, merged by Fable without knowing which model wrote which set.

| Model | Hooks written | In final set | Only this model | Rejected |
|---|---|---|---|---|
| Sonnet 5.5 | 321 | 262 | 6 | 12 |
| Opus 5.5 | 304 | 274 | 8 | 12 |
| Fable 5.2 | 371 | 358 | 70 | 6 |

387 hooks were kept. Fable plus either other model covers 98% of them. The merger was also Fable, so it may favour its own phrasing; the round-trip filter is the neutral check.

## Using the output in Torchfind

- `out/hooks.json`: per entry, its `forms` (join these to Torchfind's doc names), hooks (`text`, `type`, optional `example`), and `confusable_with`. Embed each hook as its own vector and score an entry by its best-matching hook. Put the hook text in a keyword field weighted below the symbol name.
- `out/section_priors.json`: per section, `{entry id: [uses, solution_uses]}`. For current section $c$ and symbol $s$, a boost of the form $\alpha \log(1 + u_{s,c}) + \beta \log(1 + U_{s,c}) - \gamma\,\mathbb{1}[f_s > c]$ favours what the section asks for ($u$: learner-written uses in $c$), what the learner has met ($U$: uses up to $c$) and demotes what the curriculum has not reached ($f_s$: first section using $s$).

## Regenerating the inventory

```bash
git clone --depth 1 https://github.com/callummcdougall/ARENA_3.0
pip install -e ".[sources]" && python -m hooks sources      # library sources into vendor/ (about 220 MB, git-ignored)
python arena/extract_arena_symbols.py --repo ARENA_3.0 --out data/ --stubs vendor/site
python arena/arena_sections.py --repo ARENA_3.0 --out data/ --stubs vendor/site
python -m hooks docs && python -m hooks inputs
```

`python -m hooks docs` imports a library when it is installed and reads its source from `vendor/site` otherwise. Run it inside an ARENA environment to fill the 260 symbols that have no excerpt yet. The sources fetched on 15 December 2026 were the latest on PyPI (torch 2.15.0, transformer_lens 4.5.0), not ARENA's exact pins for every library.

## Known limits

- Method owners are partly guessed. `resolution` in `arena_symbols.csv` says how each name was resolved (`import`, `typed`, `by_name`).
- 642 attribute names in ARENA's solutions could not be attached to a library (config fields, plot methods, API response fields). They are listed in `arena_symbols.json` under `unresolved_attributes` and get no hooks.
- Hooks are written from docstrings and the models' knowledge. A wrong hook sends learners to the wrong symbol, so run the round-trip filter and spot-check `rejected` before indexing.
