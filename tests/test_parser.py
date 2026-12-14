from aspectir.benchmark import build_benchmark, signature_queries
from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.benchmark.parser import evaluate_parser, parse_query
from aspectir.datasets import MAMSAdapter

LEX = AspectLexicon.load("restaurant")


def test_parse_template_conflict_query():
    r = parse_query("Great food but poor service.", LEX)
    assert r.ok
    got = {(c.aspect, c.sentiment) for c in r.constraints}
    assert got == {("food", "positive"), ("service", "negative")}


def test_parse_template_same_polarity():
    r = parse_query("Find positive food and positive service.", LEX)
    assert r.ok
    got = {(c.aspect, c.sentiment) for c in r.constraints}
    assert got == {("food", "positive"), ("service", "positive")}


def test_parse_both_correlative_propagates_shared_sentiment():
    # template_v1 same-polarity variant 2: ONE sentiment word, two aspects
    r = parse_query("Reviews praising both food and service.", LEX)
    assert r.ok
    got = {(c.aspect, c.sentiment) for c in r.constraints}
    assert got == {("food", "positive"), ("service", "positive")}


def test_parse_aspect_only():
    r = parse_query("Find reviews mentioning food.", LEX)
    assert r.ok and r.constraints[0].aspect == "food"
    assert r.constraints[0].sentiment is None


def test_parse_failure_returns_not_ok():
    r = parse_query("What is the meaning of life?", LEX)
    assert not r.ok and not r.constraints


def test_parser_exact_match_on_project_templates(fixtures_dir):
    """Parser must cover 100% of our own deterministic template set."""
    lex = AspectLexicon.load("restaurant")
    adapter = MAMSAdapter(domain="restaurant", lexicon=lex)
    ing = adapter.ingest(fixtures_dir / "mams/fixture_test.xml")
    bench = build_benchmark(dataset="mams_acsa", domain="restaurant", split="test",
                            documents=ing.corpus, annotations=ing.annotations, lexicon=lex)
    stats = evaluate_parser(bench.queries, lex)
    assert stats.total == stats.exact, f"parser coverage broke: {stats.as_dict()}"
    assert stats.total >= 10
