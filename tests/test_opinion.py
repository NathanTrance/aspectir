import json

from aspectir.opinion import MockNLI, build_hypothesis, entailment_index


def test_entailment_index_read_from_config_not_hardcoded(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"},
        "label2id": {"entailment": 0, "neutral": 1, "contradiction": 2},
    }))
    # deliberate NON-default layout → proves no hardcoding
    assert entailment_index(model) == 0


def test_entailment_default_layout(tmp_path):
    model = tmp_path / "model2"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "label2id": {"contradiction": 0, "neutral": 1, "entailment": 2},
    }))
    assert entailment_index(model) == 2


def test_hypothesis_wording():
    assert build_hypothesis("service", "negative") == \
        "The reviewer expresses a negative opinion about service."


def test_mock_nli_fixture_grade():
    mock = MockNLI({"text": {("food", "positive")}})
    assert mock.fixture_grade is True
    assert mock.score("text", "food", "positive") == 0.95
    assert mock.score("text", "food", "negative") == 0.05
