from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.datasets import ACOSAdapter, MAMSAdapter, audit_splits


def _mams(fixtures_dir):
    lex = AspectLexicon.load("restaurant")
    return MAMSAdapter(domain="restaurant", lexicon=lex)


def test_mams_ingest_counts_and_ids(fixtures_dir):
    r = _mams(fixtures_dir).ingest(fixtures_dir / "mams/fixture_train.xml")
    assert r.split == "train"
    assert len(r.corpus) == 9
    assert r.corpus[0].doc_id == "mams_acsa:train:1001"
    assert not r.corpus[0].synthetic
    by_id = {a.doc_id: a for a in r.annotations}
    assert {o.sentiment for o in by_id["mams_acsa:train:1001"].opinions} == {"positive", "negative"}
    # raw spans preserved without inventing mappings
    assert by_id["mams_acsa:train:1001"].raw_terms[0].term == "food"


def test_mams_conflicting_aspects_not_ambiguous(fixtures_dir):
    r = _mams(fixtures_dir).ingest(fixtures_dir / "mams/fixture_train.xml")
    by_id = {a.doc_id: a for a in r.annotations}
    assert not by_id["mams_acsa:train:1001"].ambiguous  # food+ & service- = different aspects


def test_mams_split_inference(fixtures_dir):
    r = _mams(fixtures_dir).ingest(fixtures_dir / "mams/fixture_test.xml")
    assert r.split == "test"
    assert len(r.corpus) == 4


def test_acos_ingest_implicit_and_unmapped(fixtures_dir):
    lex = AspectLexicon.load("laptop")
    r = ACOSAdapter(domain="laptop", lexicon=lex,
                    dataset_name="acos_laptop").ingest(fixtures_dir / "acos/laptop_fixture_train.tsv")
    assert r.split == "train"
    assert len(r.corpus) == 5
    by_text = {d.text: a for d, a in zip(r.corpus, r.annotations)}

    implicit = by_text["Runs fast for everything I need ."].opinions[0]
    assert implicit.implicit_aspect and implicit.implicit_opinion
    assert implicit.aspect_span is None and implicit.opinion_span is None
    assert implicit.aspect == "performance"
    assert implicit.sentiment == "positive"  # sentiment 2 = positive (verified ACOS Readme)

    mapped = {o.aspect for o in by_text["The battery life is impressive but the screen is dull ."].opinions}
    assert mapped == {"battery", "display"}
    # token spans preserved verbatim, end-exclusive convention documented
    spans = by_text["The battery life is impressive but the screen is dull ."].opinions[0]
    assert spans.aspect_span == "1,3" and spans.opinion_span == "4,5"

    unmapped = by_text["Webinars constantly drop on this thing ."].opinions[0]
    assert unmapped.aspect is None
    assert unmapped.category_raw == "FANCY_FEATURE#USABILITY"
    assert unmapped.sentiment == "negative"  # sentiment 0 = negative
    assert any("unmapped" in w for w in r.warnings)


def test_acos_restaurant_facet_mapping(fixtures_dir):
    lex = AspectLexicon.load("restaurant")
    r = ACOSAdapter(domain="restaurant", lexicon=lex,
                    dataset_name="acos_restaurant").ingest(fixtures_dir / "acos/restaurant_fixture_dev.tsv")
    by_text = {d.text: a for d, a in zip(r.corpus, r.annotations)}
    assert r.split == "dev"
    assert {o.aspect for o in by_text["Delicious dessert , friendly staff ."].opinions} == {"food", "service"}
    venue = by_text["The venue looks nice , though the portions were small ."].opinions
    assert venue[0].aspect == "ambience" and venue[0].implicit_aspect
    assert venue[1].aspect == "food" and venue[1].sentiment == "negative"


def test_audit_removes_train_duplicate_of_heldout(fixtures_dir):
    train = _mams(fixtures_dir).ingest(fixtures_dir / "mams/fixture_train.xml")
    test = _mams(fixtures_dir).ingest(fixtures_dir / "mams/fixture_test.xml")
    corpus = train.corpus + test.corpus
    annotations = train.annotations + test.annotations
    new_corpus, new_ann, report = audit_splits(corpus, annotations, dataset="mams_acsa")
    # 1009 (train) is an exact duplicate of test 2003 → train side removed
    assert "mams_acsa:train:1009" in report.removed_doc_ids
    kept = {d.doc_id for d in new_corpus}
    assert "mams_acsa:train:1009" not in kept
    assert "mams_acsa:test:2003" in kept
    assert len(new_corpus) == len(corpus) - 1


def test_audit_flags_near_duplicates_synthetic_case(tmp_path):
    from aspectir.schemas import Document

    docs = [
        Document(doc_id="x:train:1", dataset="x", domain="r", split="train",
                 text="the food was great and the service was fast", source_group="x:1"),
        Document(doc_id="x:test:1", dataset="x", domain="r", split="test",
                 text="the food was great and the service was fast ish", source_group="x:2"),
    ]
    # exact dup would be *removed*; this near-dup (j≈0.875) is only flagged at 0.8 threshold
    _, _, report = audit_splits(docs, [], near_dup_jaccard=0.8)
    assert report.near_duplicates  # flagged, not removed
    assert not report.removed_doc_ids
