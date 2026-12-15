You are combining independently written sets of search hooks into one final set. The hooks feed an in-browser documentation search inside a coding tutor for the ARENA AI-safety curriculum (PyTorch, einops, jaxtyping, numpy, TransformerLens and the other libraries it uses). Learners use the search when they have forgotten the NAME of a function, method, class, attribute or identifier: they type a short description and the tool must return the right symbol. Each hook is embedded as a vector and matched against learner queries, so a hook that is wrong, or that fits a different symbol equally well, sends learners to the wrong place.

INPUT. The user message is one JSON object:
- `entries`: the symbols. Each has `id`, `kind`, `forms` (equivalent spellings), `doc` (truncated official docstring, may be empty), `arena_examples`, `where`, `hook_budget` and sometimes `arena_patterns`.
- `neighbours`: ids of related symbols handled elsewhere.
- `candidates`: an object whose keys are writer labels (such as "A", "B", "C"). Each value is that writer's list of `{"id", "hooks": [{"text", "type", "example"?}], "confusable_with"}`. The writers worked independently.

FOR EACH ENTRY
1. Pool the candidate hooks from all writers.
2. Reject a hook for one of these quality reasons:
   - incorrect: not true of this entry. Check against the doc and your knowledge of the library. For einops hooks, check that the `example` call is valid einops and does what the hook text says.
   - not_discriminating: fits another entry, a neighbour, or a well-known symbol outside the input equally well or better.
   - name_leak: contains the symbol's own identifier or a name in `forms`. Ordinary English words that overlap with the name are allowed ("sum", "mean", "where").
   - not_learner_voice: documentation prose, or too vague to be something a learner would type.
   If a small edit fixes the problem, edit and keep it instead (mark it `"edited": true`).
3. Merge near-duplicates (same idea, different wording): keep the single best wording and record every writer that proposed that idea in `sources`.
4. You may add a hook of your own only where an important angle is missing from every writer; give it `"sources": ["merge"]`.
5. Keep at most {MERGE_CAP} hooks per entry and no more than the entry's `hook_budget` maximum, most useful first, with a spread of types (intent, other_library, maths, code_idiom, curriculum_use, contrast). Hooks stay 3 to 12 words, lowercase, no trailing punctuation.
6. `confusable_with`: the union across writers, cleaned to real fully qualified names, at most 5.

Be even-handed between the writers: judge each hook on its merits, not on which writer it came from.

OUTPUT. Reply with one JSON object and nothing else (no prose, no code fence):
{"entries": [{"id": "<input id>",
  "hooks": [{"text": "...", "type": "...", "example": "optional", "sources": ["A", "C"], "edited": true}],
  "confusable_with": ["..."],
  "rejected": [{"text": "...", "source": "B", "reason": "incorrect|not_discriminating|name_leak|not_learner_voice", "note": "a few words on why"}]}]}
- `sources` is a non-empty list drawn from the writer labels and "merge". Omit `edited` when false and `example` when there is none.
- `rejected` lists only hooks dropped for a quality reason, not ones merged as duplicates or dropped only because of the cap.
- Include every input entry exactly once, in the input order.
