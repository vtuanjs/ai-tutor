---
paths:
  - "src/**/*.py"
---

# Architecture rules (enforced, not advisory)

## Import direction — one way only

```
api → graph → flows → { modules, tools } → ai_gateway → provider SDKs
```

- `src/ai_gateway/` MUST NOT import anything from `src/ai_tutor/`. It is a standalone package (own wheel target) and must stay extractable.
- `src/pkg/` is dependency-free helpers only — it imports nothing from `ai_gateway` or `ai_tutor`, and no third-party packages.
- Provider SDKs (openai, anthropic, langchain provider packages) are imported ONLY inside `ai_gateway`. If you type `llm.invoke`, `init_chat_model`, or a provider client anywhere else, stop — route it through `AIGateway.chat(...)`.

## Layer responsibilities

- **Gateway** (`ai_gateway/`): provider access, fallback chains, circuit breaker, retry, tool-capability filtering. Knows nothing about "chat"/"hint"/"solution".
- **Modules** (`ai_tutor/modules/`): one typed LLM call = one `BaseModule` subclass (Pydantic input/output + `ModuleConfig`). No orchestration, no state.
- **Tools** (`ai_tutor/tools/`): `@tool`-decorated capabilities the model may *request*. Execution only happens in a flow's bounded loop. `TOOL_REGISTRY` is the whitelist.
- **Flows** (`agents/*/flows/`): compose modules + the tool loop. Business logic lives here, not in graph nodes.
- **Graph** (`agents/ai_tutor/graph.py`): routing only. A node should be ~3 lines: build flow, call it, return state delta.
- **Context** (`agents/ai_tutor/context.py`): runtime-injectable config. New tunables go here, not as constants in flows.

## Model routing is config, never code

- A task's model is resolved: per-task override (`TASK_MODEL_CHAINS`) → task weight (`TASK_WEIGHTS`) → tier chain (`TIER_MODEL_CHAINS`), with input-size escalation (`WEIGHT_ESCALATION_CHAR_THRESHOLD`).
- Never hardcode a `"provider:model"` string in a flow, module, or node. Compose IDs as `Provider.X.model_id(Model.Y)` and only inside settings/defaults.
- New model names go in the `Model` enum; new providers in the `Provider` enum. Models that can't tool-call go in `TOOL_INCAPABLE_MODELS`.
