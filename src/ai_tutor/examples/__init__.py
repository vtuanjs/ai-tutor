"""Dynamic few-shot example bank for hint/solution prompts.

A couple of fixed examples baked directly into `DEFAULT_HINT_PROMPT`/
`DEFAULT_SOLUTION_PROMPT` (`ai_tutor.modules.hint`/`ai_tutor.modules.
solution`) weren't enough to keep hint/step output consistent across the
wide range of question types the tutor sees — and couldn't grow to cover
that range without bloating the prompt on every call. This package replaces
them with a curated bank of worked examples, kept in sync with
Postgres+pgvector (`catalog.sync_examples`, `just sync-examples`), retrieved
by embedding similarity to the student's actual question
(`retriever.ExampleRetriever`) and injected into the module's prompt input.
Retrieval is best-effort (embedding model down, DB unreachable, bank
unsynced, or no close match all degrade to no example) — there's no static
fallback anymore, so keeping the bank synced (`just sync-examples`) matters
more than it would if this were merely supplementary.

Examples are authored per domain — one package per `ToolDomain` (`math/`,
`physics/`, `text/`, `measurement/`, `quant/`, `datetime/`, `chemistry/`),
each with an `examples.py` exposing that domain's `EXAMPLES` — the same
per-domain-package shape as `ai_tutor.tools` (`math/tools.py`'s `RAW_TOOLS`,
one package per domain). `bank.py` aggregates every domain's `EXAMPLES` into
one flat list for `catalog.py`/`retriever.py` to consume; the domain
grouping itself is a code-organization aid, not part of storage/retrieval
(retrieval ranks purely by question similarity, scoped only by hint-vs-
solution)."""
