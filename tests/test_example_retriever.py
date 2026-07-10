"""Tests for ExampleRetriever/format_examples, stubbed at the embedding and
store layer — no real Postgres, no network."""

from examples.bank import ExampleSpec
from examples.retriever import ExampleRetriever, format_examples
from modules.hint import HintOutput
from modules.solution import SolutionOutput
from storages.interface import ExampleOutputField
from tool_names import ToolDomain


class _StubStore:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    async def retrieve(
        self, *, output_field, embedding, limit, domain_id=None, grade=None, school=None
    ):
        self.calls.append(
            {
                "output_field": output_field,
                "embedding": embedding,
                "limit": limit,
                "domain_id": domain_id,
                "grade": grade,
                "school": school,
            }
        )
        return self.rows[:limit]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


async def test_retrieve_rehydrates_hint_output(monkeypatch):
    store = _StubStore([{"question": "q1", "output": {"hints": ["h1", "h2"]}}])
    monkeypatch.setattr("examples.retriever.embed_text", lambda text: _async([1.0, 0.0]))
    monkeypatch.setattr("examples.retriever.get_few_shot_example_store", lambda: store)

    retriever = ExampleRetriever()
    examples = await retriever.retrieve(output_field=ExampleOutputField.HINT, question="q")

    assert len(examples) == 1
    assert examples[0].hint_output == HintOutput(hints=["h1", "h2"])
    assert store.calls[0]["output_field"] == ExampleOutputField.HINT


async def test_retrieve_rehydrates_solution_output(monkeypatch):
    payload = {"overview": "o", "steps": ["s1"], "final_answer": "42"}
    store = _StubStore([{"question": "q1", "output": payload}])
    monkeypatch.setattr("examples.retriever.embed_text", lambda text: _async([1.0, 0.0]))
    monkeypatch.setattr("examples.retriever.get_few_shot_example_store", lambda: store)

    retriever = ExampleRetriever()
    examples = await retriever.retrieve(output_field=ExampleOutputField.SOLUTION, question="q")

    assert examples[0].solution_output == SolutionOutput(**payload)


async def test_retrieve_passes_domain_grade_school_through_to_the_store(monkeypatch):
    store = _StubStore([])
    monkeypatch.setattr("examples.retriever.embed_text", lambda text: _async([1.0, 0.0]))
    monkeypatch.setattr("examples.retriever.get_few_shot_example_store", lambda: store)

    retriever = ExampleRetriever()
    await retriever.retrieve(
        output_field=ExampleOutputField.HINT,
        question="q",
        domain=ToolDomain.MATH,
        grade="5",
        school="middle-school",
    )

    assert store.calls[0]["domain_id"] == ToolDomain.MATH.value
    assert store.calls[0]["grade"] == "5"
    assert store.calls[0]["school"] == "middle-school"


async def test_retrieve_returns_empty_for_blank_question():
    retriever = ExampleRetriever()
    assert await retriever.retrieve(output_field=ExampleOutputField.HINT, question="") == []


async def test_retrieve_degrades_to_empty_on_store_failure(monkeypatch):
    class _BoomStore:
        async def __aenter__(self):
            raise RuntimeError("db down")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr("examples.retriever.embed_text", lambda text: _async([1.0, 0.0]))
    monkeypatch.setattr("examples.retriever.get_few_shot_example_store", lambda: _BoomStore())

    retriever = ExampleRetriever()
    assert await retriever.retrieve(output_field=ExampleOutputField.HINT, question="q") == []


async def test_retrieve_skips_malformed_rows(monkeypatch):
    store = _StubStore([{"question": "bad", "output": {"not": "a hint"}}])
    monkeypatch.setattr("examples.retriever.embed_text", lambda text: _async([1.0, 0.0]))
    monkeypatch.setattr("examples.retriever.get_few_shot_example_store", lambda: store)

    retriever = ExampleRetriever()
    assert await retriever.retrieve(output_field=ExampleOutputField.HINT, question="q") == []


def test_format_examples_returns_none_when_empty():
    assert format_examples(ExampleOutputField.HINT, []) is None


def test_format_hint_examples_includes_question_and_numbered_hints():
    examples = [ExampleSpec(key="", question="q1", hint_output=HintOutput(hints=["a", "b"]))]
    text = format_examples(ExampleOutputField.HINT, examples)
    assert "Example 1" in text
    assert "q1" in text
    assert "1. a" in text and "2. b" in text


def test_format_solution_examples_includes_all_fields():
    examples = [
        ExampleSpec(
            key="",
            question="q1",
            solution_output=SolutionOutput(overview="ov", steps=["s1"], final_answer="42"),
        )
    ]
    text = format_examples(ExampleOutputField.SOLUTION, examples)
    assert "q1" in text and "ov" in text and "1. s1" in text and "42" in text


async def _async(value):
    return value
