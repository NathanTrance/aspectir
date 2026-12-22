import json

import pytest

from aspectir.opinion.finetune_data import build_nli_examples, write_training_file


def test_nli_examples_built_from_gold_only(fixtures_dir):
    # fixture train XML has gold polarities; enumerate examples
    ex = build_nli_examples(prepared_dir=_prepared_fixture(fixtures_dir), dataset="mams_acsa")
    assert ex, "no examples built"
    entail = [e for e in ex if e["label"] == "entailment"]
    contra = [e for e in ex if e["label"] == "contradiction"]
    assert entail and contra
    # gold food+ on doc 1001 -> an entail wording exists
    assert any(e["hypothesis"] == "The food was good." for e in entail)
    # and the opposite-polarity wording is a gold-verified contradiction
    assert any(e["hypothesis"] == "The food was bad." for e in contra)
    # neutral wording never entails for gold non-neutral aspect
    bad = [e for e in ex if e["premise"].startswith("The food was delicious but")
           and e["label"] == "entailment" and "okay" in e["hypothesis"]]
    assert not bad


def test_no_absence_assumed_and_no_duplicates(fixtures_dir):
    ex = build_nli_examples(prepared_dir=_prepared_fixture(fixtures_dir), dataset="mams_acsa")
    keys = [(e["premise"], e["hypothesis"], e["label"]) for e in ex]
    assert len(keys) == len(set(keys)), "duplicate (premise,hypothesis,label)"
    # a sentence whose gold has ONLY ambience must not produce food hypotheses
    amb_only = [e for e in ex if "decor was beautiful" in e["premise"]]
    assert amb_only, "expected the ambience-only fixture sentence"
    assert all("ambience" in e["hypothesis"] for e in amb_only), \
        "aspects absent from gold must never become training pairs"


def test_train_split_guard(fixtures_dir, monkeypatch):
    # an annotation whose document is not in the split's corpus must be refused
    import aspectir.opinion.finetune_data as fd

    real = fd.load_prepared_split

    def leaky(prepared_dir, dataset, split):
        docs, anns, queries, qrels = real(prepared_dir, dataset, split)
        foreign = anns[0].model_copy(update={"doc_id": "mams_acsa:test:not-in-train"})
        return docs, anns + [foreign], queries, qrels

    monkeypatch.setattr(fd, "load_prepared_split", leaky)
    with pytest.raises(ValueError, match="wrong split"):
        build_nli_examples(prepared_dir=_prepared_fixture(fixtures_dir), dataset="mams_acsa")


def test_writer_stats(fixtures_dir, tmp_path):
    ex = build_nli_examples(prepared_dir=_prepared_fixture(fixtures_dir), dataset="mams_acsa")
    stats = write_training_file(ex[:10], tmp_path / "nli.jsonl")
    assert stats["examples"] == 10 and stats["entailment"] + stats["contradiction"] == 10
    rows = [json.loads(l) for l in (tmp_path / "nli.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(rows) == 10 and set(rows[0]) == {"premise", "hypothesis", "label"}


def _prepared_fixture(fixtures_dir):
    """Prepare the tiny MAMS fixture into a temp prepared dir (train split only)."""
    import tempfile
    from pathlib import Path

    from aspectir.config import CorpusConfig
    from aspectir.pipeline import prepare_stage

    tmp = Path(tempfile.mkdtemp(prefix="nli-fx-"))
    prepare_stage(
        [CorpusConfig(name="mams_acsa", adapter="mams", domain="restaurant",
                      path="mams/fixture_train.xml")],
        data_root=str(fixtures_dir), prepared_dir=tmp,
    )
    return tmp
