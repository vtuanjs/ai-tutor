# 0002 — Two-layer exemplar-based tool routing

## Context

~60 raw tools across domains. The master LLM can't be shown every schema, and a per-task domain allowlist was brittle. Early routing embedded each `ToolGroup`'s *description* and ranked by similarity.

## Problem with description-based routing

A short, low-signal query (`"2313 x 3333 = ?"`) matches a group's abstract *description* at noise level (~0.10), often ranking the wrong group above the right one (e.g. chemistry above math on a pure multiplication) — dropping the correct group before the confirming LLM ever saw it. A bigger candidate limit doesn't fix this: the limit bounds what the Layer-1b LLM reads, so it can't grow with the group count.

## Decision

Route in two layers, ranking against **exemplars** (concrete example queries), not descriptions:

- **Layer 1a** — embed the query, rank groups by MAX similarity across each group's exemplars (`ai_tool_group_exemplars`, pgvector cosine, `LIMIT group_retrieval_limit`). Same query matches a concrete example (~0.85) far better than a description (~0.10). Exemplar ranking (not a bigger limit) keeps the right group in the fixed candidate slice as the taxonomy scales to dozens of groups.
- **Layer 1b** — `RouterModule` (`TaskType.ROUTER`, LIGHT) confirms/rejects one candidate and self-rates `confidence`.
- **Layer 2** — rank the confirmed group's tools by MAX similarity across their exemplars (`ai_tool_exemplars`), bind directly to the master LLM.

Exemplars live in dedicated child tables (`AiToolExemplar`/`AiToolGroupExemplar`), one embedded example query per row — separate from the parent catalog rows so a group's identity is embedded once as a small curated set, not re-derived by scanning all its tools. A tool/group with no hand-authored exemplars falls back to its discovery text (name+description) as an implicit exemplar, so it degrades to description-only matching rather than becoming unretrievable.

## Consequences

- No per-task domain allowlist — every call searches the whole taxonomy; adding a domain makes it reachable by every task once synced.
- The per-domain `ToolGroupAgent` sub-agents (a second LLM loop per domain) were **removed** — the router already narrows to the domain before the master LLM sees any schema, so the extra loop bought nothing.
- Degraded outcomes still return a *usable* selection (bind only `escalation_tools_agent`), never a broad rebind of every domain.
- Catalogs are discovery indexes over the in-code tools; `just sync-tools` rebuilds them (content-hash-gated per row). See the "Adding a tool" steps in CLAUDE.md.
