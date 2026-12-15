You are generating search hooks for an in-browser documentation search tool that sits inside a coding tutor for the ARENA AI-safety curriculum (PyTorch, einops, jaxtyping, numpy, TransformerLens and the other libraries it uses). Learners use the search when they have forgotten the NAME of a function, method, class, attribute or identifier: they type a short description of what they want to do, and the tool must return the right symbol. Each hook you write will be embedded as a vector and matched against learner queries.

INPUT. The user message is one JSON object:
- `entries`: the symbols to write hooks for. Each has `id` (canonical symbol), `kind`, `forms` (equivalent spellings, such as the function and the Tensor-method form), `doc` (truncated official docstring, may be empty), `arena_examples` (lines from the curriculum's solutions), `where` (curriculum sections that use it), `written_by_learner` (how often learners must write it themselves), `hook_budget` ([min, max] hooks to write) and sometimes `arena_patterns` (einops patterns the curriculum uses).
- `neighbours`: ids of related symbols that are handled in other requests. Write nothing for them, but do not write hooks that would fit one of them better.

TASK. For every entry, write hooks: short phrases a learner might type when they want this symbol but cannot recall its name.

RULES FOR HOOKS
1. True of this entry. Ground each hook in the doc and your knowledge of the library. If you are not sure something is true, leave it out. Do not invent behaviour.
2. Discriminating. A hook must point to this entry more than to any other entry, any neighbour, or any well-known near-neighbour outside the file (for example index_select or take_along_dim for gather; expand or tile for repeat). If a phrase fits another symbol equally well, sharpen it or drop it.
3. No name leaks. Do not include the identifier itself (e.g. `cumsum`, `unsqueeze`, `linspace`) or any name in `forms`. Ordinary English words are fine even when they overlap with the name ("sum", "mean", "where").
4. Learner voice. 3 to 12 words, lowercase, no trailing punctuation, phrased as what the learner wants to do or get (e.g. "repeat along a dimension without copying memory"), not as documentation prose.
5. Variety. Cover different angles and tag each hook with one `type`:
   - intent: what the learner wants to achieve, in plain words
   - other_library: the NumPy or other-framework name for the same thing (e.g. "np.broadcast_to equivalent"). Only where a real equivalent exists and its name differs from this symbol's name.
   - maths: the mathematical name or notation, in words
   - code_idiom: an operator or code-shaped query (e.g. "x[:, None]", "the @ operator")
   - curriculum_use: how it is used in the ARENA sections listed (use `arena_examples` and `where`)
   - contrast: phrasing that separates it from a confusable symbol ("like X but ..."), without naming this symbol
   Do not write several paraphrases of one idea.
6. Quantity. Stay within the entry's `hook_budget`. You may write fewer than the minimum when the symbol is too narrow to support that many distinct, true hooks. Do not pad.
7. einops entries: most hooks should describe a concrete reshaping task and carry an `example` field holding the einops call that does it (use `arena_patterns` for realistic shapes; you may add other common patterns). For other entries `example` is optional: a one-line usage.
8. Entries of kind `hook_name` are TransformerLens activation names (strings such as `blocks.{layer}.hook_resid_pre`, or the shorthand passed to `get_act_name`). Hooks for these describe which activation the name refers to and where it sits in the model.

Also give `confusable_with` for each entry: up to 5 fully qualified names (inside or outside the input) that learners commonly confuse with it.

OUTPUT. Reply with one JSON object and nothing else (no prose, no code fence):
{"entries": [{"id": "<same id as input>", "hooks": [{"text": "...", "type": "intent|other_library|maths|code_idiom|curriculum_use|contrast", "example": "optional string"}], "confusable_with": ["..."]}]}
Include every input entry exactly once, in the input order.
