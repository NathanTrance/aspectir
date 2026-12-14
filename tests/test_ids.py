from aspectir.ids import (
    constraint_signature,
    doc_id_for,
    jaccard_tokens,
    need_id_for,
    normalize_text,
    query_id_for,
    seed_from,
    text_hash,
)
from aspectir.schemas import Constraint


def test_normalize_and_hash():
    assert normalize_text("  The FOOD!!  was—delicious. ") == "the food was delicious"
    assert text_hash("The food was great.") == text_hash("the FOOD was GREAT !")
    assert text_hash("food") != text_hash("service")


def test_signature_canonical_order():
    a = [Constraint(aspect="service", sentiment="negative"), Constraint(aspect="food", sentiment="positive")]
    b = [Constraint(aspect="food", sentiment="positive"), Constraint(aspect="service", sentiment="negative")]
    assert constraint_signature(a) == constraint_signature(b) == "food+&service-"
    assert need_id_for("restaurant", a) == "restaurant:food+&service-"


def test_doc_and_query_ids():
    assert doc_id_for("mams_acsa", "test", 7) == "mams_acsa:test:0007"
    assert query_id_for("mams_acsa", "train", 3, 0) == "q:mams_acsa:train:0003:0"


def test_seeds_deterministic():
    assert seed_from("a", 1) == seed_from("a", 1)
    assert seed_from("a", 1) != seed_from("a", 2)


def test_jaccard():
    assert jaccard_tokens("the food is great", "the food was great") == pytest.approx(3 / 5)
    assert jaccard_tokens("food", "service") == 0.0


import pytest
