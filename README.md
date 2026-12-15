# torchfind-hooks

Search hooks for [Torchfind](https://torchfind.rafi-ai.chatgpt.site), the in-browser docs search for an ARENA coding tutor.

A learner who has forgotten a function's name types a description ("repeat along a dimension without copying memory"). Docstrings rarely use those words, so the search misses. This repo builds the fix offline: for every library symbol the ARENA curriculum uses, three Claude models write short learner-style phrases ("hooks"), a fourth pass merges them, and a duplicate check drops any hook that sits on two unrelated symbols. Nothing generative runs when a learner searches.

```mermaid
flowchart LR
    A[ARENA repo] --> B[symbol inventory<br/>by section and exercise]
    L[library sources<br/>or installed libraries] --> D[docstring excerpts]
    B --> I[entries in shards<br/>data/inputs]
    D --> I
    I --> G[generate<br/>Sonnet, Opus, Fable<br/>Batch API]
    G --> M[merge blind<br/>Batch API]
    M --> R[duplicate check]
    R --> X[out/hooks.json<br/>out/section_priors.json]
```

## Status

| Step | State |
|---|---|
| Symbol inventory and section breakdown (`data/arena_*.{csv,json}`) | done, reproducible from this repo |
| Docstring excerpts (`data/docs.json`) | done: 830 of 1,090 symbols have one |
| Generation inputs (`data/inputs/`) | done: 1,054 entries in 36 shards |
| Pilot on sections 0.0 and 0.1 (`data/pilot/`) | done: 48 entries, 3 models, merged |
| Full generation and merge (run `full`) | done on 15 December 2026: 7,439 hooks for all 1,054 entries, merged by Fable |
| Merger comparison (runs `full-merger-opus`, `full-merger-sonnet`) | done: Opus and Sonnet favour Fable's hooks about as much as Fable does |
| Round-trip filter | run once, **not used**: it dropped 69% of the hooks regardless of quality |
| Duplicate check and export | done: `out/hooks.json` holds 7,437 hooks (`out/` and `runs/` are git-ignored) |
| Joining to Torchfind's index, and evaluation | not started; both happen on the Torchfind side |

The Batch API code ran against the live API on 15 December 2026 with the Anthropic Python SDK 2.21.0. "Full run result" below has the numbers.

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
python -m hooks dupes --run full         # drop hooks shared by unrelated entries; add --near <embedding model> to list near-duplicates
python -m hooks export --run full --source deduped   # out/hooks.json, out/section_priors.json (--source merged, deduped or filtered)
```

`--only torch-core numpy` restricts any submit command to shards with those prefixes. `--merger claude-opus-5-5` changes the merging model. To compare mergers on the same candidates, copy `runs/full/gen` into a new run folder and run `submit-merge --run <new run> --merger <model id>` there.

`python -m hooks roundtrip --run full --model hotchpotch/bekko-embedding-v1-a25m` is the round-trip filter. It still runs, but its result is not used (see "Full run result").

The embedding commands (`roundtrip`, `dupes --near`) need `pip install -e ".[embed]"` and a PyTorch build for your machine. PyTorch stopped publishing Intel-Mac builds after 2.2.2, so on an Intel Mac use a separate Python 3.11 environment with `torch==2.2.2`, `numpy<2` and `transformers==4.57.6`.

## Cost

`python -m hooks estimate` prints about **$67 at batch prices** for everything (generation about $31, merge about $37). That figure assumes 2.5 characters per token, the midpoint of each entry's hook budget, and one thinking token per visible output token. `runs/<run>/usage.json` records the real token counts as results are collected.

The full run cost about **$63**: generation $26 (Sonnet $3, Opus $5, Fable $18) and the Fable merge $37. The two comparison merges added $19 (Opus $12, Sonnet $7).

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

387 hooks were kept. Fable plus either other model covers 98% of them. The merger was also Fable, which raised the question of whether it favoured its own phrasing; the full run tested that with two other mergers.

## Full run result

All 1,054 entries, 15 December 2026, same prompts as the pilot, merged by Fable.

| Model | Hooks written | In final set | Only this model | Rejected |
|---|---|---|---|---|
| Sonnet 5.5 | 6,224 | 5,464 | 384 | 334 |
| Opus 5.5 | 5,376 | 5,047 | 223 | 128 |
| Fable 5.2 | 6,749 | 6,522 | 1,104 | 41 |

7,439 hooks were kept, 7.1 per entry: 3,880 proposed by all three models, 1,841 by two, 1,711 by one, and 7 written by the merger.

What needed redoing:

- Fable ran out of output tokens on the three largest torch-core shards, because thinking tokens count towards `max_tokens`. `GEN_MAX_TOKENS` went from 32,000 to 64,000 and the resubmission succeeded.
- Four outputs each skipped one entry. A resubmission fixed three. Opus skipped the `TransformerBridge` class twice, so that entry was requested alone, with the rest of its shard as neighbours, and spliced in (recorded in the output file's `problems`).

### Does the merger favour its own hooks?

The merge was repeated with Opus and with Sonnet on the same 108 candidate sets, writers hidden as A/B/C.

| Merger | Final hooks | Credited to Fable alone | To Sonnet alone | To Opus alone | Fable's candidates kept word for word |
|---|---|---|---|---|---|
| Fable | 7,439 | 1,104 (14.8%) | 384 (5.2%) | 223 (3.0%) | 78% |
| Opus | 7,363 | 1,001 (13.6%) | 403 (5.5%) | 197 (2.7%) | 76% |
| Sonnet | 7,194 | 1,025 (14.2%) | 452 (6.3%) | 201 (2.8%) | 62% |

Every merger credits about 88% of its final set to Fable, against about 74% to Sonnet and 68% to Opus. Of the 1,104 hooks the Fable merger credited to Fable alone, the Opus merger kept 84% word for word. Self-preference exists but is small: Fable keeps about 10% more Fable-only hooks than the other two mergers do, Sonnet tilts slightly towards its own, and Opus not at all. Sonnet rewrites the most (18% of its final hooks match no writer's wording, against 8% for Opus and 4% for Fable). The export uses the Fable merge.

### Round-trip filter: not used

`roundtrip` keeps a hook only if its own entry ranks in the top 3 when the hook is scored against every entry's other hooks. With `hotchpotch/bekko-embedding-v1-a25m` it kept 2,330 of 7,439 hooks and left 249 entries with none. It dropped 69% of hooks whether one, two or three models had proposed them, so it does not measure hook quality. An entry's hooks are written to differ from one another (intent, maths, contrast, curriculum use), so a hook is often closer to a related entry's hooks than to its own siblings: "name the y axis of my plot" was dropped from `matplotlib.pyplot.ylabel` because `xlabel`'s hooks sit closer.

### Duplicate check

`dupes` compares hook text across entries, ignoring case, spacing and closing punctuation. 18 texts sit on more than one entry:

- 17 are ties between the same operation in two libraries or classes ("natural logarithm of each element" on `numpy.log` and `torch.log`). The entries share their final name. The ties are kept, because the phrase is right for both; `--drop-twins` removes them.
- 1 is shared by entries with different names ("np.single equivalent dtype" on `torch.float` and `torch.float32`) and is dropped from both.

The export therefore holds 7,437 hooks.

`dupes --near <embedding model>` lists pairs of hooks on different entries with cosine similarity of 0.95 or more, and drops nothing. There are 37 such pairs, and 13 of them are mirrored contrast hooks: "key weights, not query weights" on `W_K` against "query weights, not key weights" on `W_Q`. The embedding model cannot tell these apart, so a search may return either entry for both phrasings.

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
- Hooks are written from docstrings and the models' knowledge. A wrong hook sends learners to the wrong symbol, and nothing in this repo tests the hooks against real learner queries. Spot-check `rejected` in `runs/<run>/merged/` and evaluate in Torchfind before relying on them.
- Contrast hooks of the form "X, not Y" embed almost identically to their mirror image on the neighbouring entry (see "Duplicate check").
- `python -m hooks leaks` flags 87 hooks in the full run as possibly containing the symbol's own name. Those read so far were attribute names that are ordinary words (`layer`, `model`, `name`, `device`).
