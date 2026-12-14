import pytest
from pydantic import ValidationError

from aspectir.schemas import (
    Constraint,
    DocAnnotations,
    Opinion,
    Query,
    TrainingGroup,
)


def test_document_basic():
    from aspectir.schemas import Document

    d = Document(doc_id="mams:test:0001", dataset="mams_acsa", domain="restaurant",
                 split="test", text="Great food.", source_group="mams:1")
    assert d.synthetic is False


def test_document_rejects_empty_text():
    from aspectir.schemas import Document

    with pytest.raises(ValidationError):
        Document(doc_id="x:test:1", dataset="x", domain="r", split="test",
                 text="   ", source_group="x:1")


def test_query_rejects_same_aspect_conflict():
    with pytest.raises(ValidationError):
        Query(
            query_id="q:1", need_id="r:food", dataset="x", split="train",
            text="t", constraints=[Constraint(aspect="food", sentiment="positive"),
                                   Constraint(aspect="food", sentiment="negative")],
            type="two_aspect_conflict", variant="template_1", provenance="template_v1",
        )


def test_multi_polarity_aspect_not_collapsed():
    ann = DocAnnotations(doc_id="d", opinions=[
        Opinion(category_raw="food", aspect="food", sentiment="positive"),
        Opinion(category_raw="food", aspect="food", sentiment="negative"),
    ])
    assert ann.polarities_for("food") == {"positive", "negative"}
    assert ann.ambiguous


def test_training_group_roundtrip():
    g = TrainingGroup(query_id="q", positive_doc_id="d1", negatives=[
        {"doc_id": "d2", "type": "polarity_reversal", "source": "real"},
        {"doc_id": "d3", "type": "partial_satisfaction", "source": "synthetic"},
    ])
    dumped = g.model_dump()
    restored = TrainingGroup.model_validate(dumped)
    assert restored.negatives[1].type == "partial_satisfaction"
    assert restored.negatives[0].source == "real"
