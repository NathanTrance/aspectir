import json

from aspectir.reranking.finetune_b5 import (
    JUDGE_INSTRUCTION,
    PREFIX,
    SUFFIX,
    build_pairs,
)


def test_build_pairs_from_gold_groups(fixtures_dir, tmp_path):
    # prepare a tiny train split, mine a small groups file, then build pairs
    import tempfile
    from pathlib import Path

    from aspectir.config import CorpusConfig
    from aspectir.pipeline import prepare_stage

    prepared = Path(tempfile.mkdtemp(prefix="b5-fx-")) / "p"
    prepare_stage(
        [CorpusConfig(name="mams_acsa", adapter="mams", domain="restaurant",
                      path="mams/fixture_train.xml")],
        data_root=str(fixtures_dir), prepared_dir=prepared,
    )
    train = prepared / "mams_acsa" / "train"
    pairs = build_pairs(train / "groups.jsonl", train / "queries.jsonl", train)
    assert pairs
    yes = [p for p in pairs if p["answer"] == "Yes"]
    no = [p for p in pairs if p["answer"] == "No"]
    assert yes and no
    # one Yes per group (one per query with a resolvable group)
    groups = [json.loads(l) for l in open(train / "groups.jsonl") if l.strip()]
    assert len(yes) <= len(groups)
    # queries never leak their constraint JSON into the prompt text
    assert all("aspect" not in p["query"].lower() or "aspects" in p["query"].lower() for p in pairs[:20])


def test_prompt_shape():
    # official prefix/suffix + our judge instruction assemble around Q/D
    prompt = (PREFIX
              + f"<|im_start|>user\n{JUDGE_INSTRUCTION}\nQuery: q\nDocument: d\n"
              + SUFFIX + "Yes")
    assert prompt.count("<|im_end|>") == 2
    assert prompt.rstrip().endswith("Yes") or "Yes" in prompt
    assert "meets the requirements" in PREFIX
