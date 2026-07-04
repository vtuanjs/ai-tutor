"""Unit tests for module `render_input` — pure content-shaping, no gateway
call needed."""

from ai_tutor.modules.hint import HintInput, HintModule, default_hint_config
from ai_tutor.modules.solution import SolutionInput, SolutionModule, default_solution_config


def test_hint_render_input_is_plain_text_without_an_image():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2", student_attempt="4"))
    assert isinstance(content, str)
    assert "2+2" in content
    assert "4" in content


def test_hint_render_input_is_multimodal_with_an_image():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2", image_url="data:image/png;base64,Zm9v"))
    assert content == [
        {"type": "text", "text": "Question:\n2+2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Zm9v"}},
    ]


def test_solution_render_input_is_plain_text_without_an_image():
    module = SolutionModule(default_solution_config())
    content = module.render_input(SolutionInput(question="2+2"))
    assert content == "Question:\n2+2"


def test_solution_render_input_is_multimodal_with_an_image():
    module = SolutionModule(default_solution_config())
    content = module.render_input(
        SolutionInput(question="2+2", image_url="data:image/png;base64,Zm9v")
    )
    assert content == [
        {"type": "text", "text": "Question:\n2+2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Zm9v"}},
    ]
