"""Tests for agents.context.TutorContext.student_level_description."""

from agents.context import TutorContext
from examples.school import SchoolLevel


def test_student_level_description_is_none_when_neither_set():
    assert TutorContext().student_level_description() is None


def test_student_level_description_with_grade_only():
    context = TutorContext(grade="8")
    assert context.student_level_description() == "Grade 8"


def test_student_level_description_with_school_only():
    context = TutorContext(school=SchoolLevel.MIDDLE)
    assert context.student_level_description() == "Middle School"


def test_student_level_description_with_both():
    context = TutorContext(grade="8", school=SchoolLevel.MIDDLE)
    assert context.student_level_description() == "Grade 8 (Middle School)"
