"""Qwen3-Reranker cross-encoder scoring (B5) — official model-card protocol.

Prompt format (per Qwen/Qwen3-Reranker-*-B model card): the query is wrapped
with an instruction, document appended, model must answer "Yes"/"No";
relevance = P(Yes) from the two-token softmax. Candidate pools must be
IDENTICAL across reranker comparisons (spec §8) — caller supplies the same
top-k run file for every reranker variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and provide "
    'Instructing and Explanation. The response format is as follow: "Instructing and Explanation for your '
    'judgement"\nJudgement: "{{Yes or No}}"\n<|im_end|>\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n"
DEFAULT_INSTRUCTION = (
    "Given a search query, retrieve passages that satisfy ALL aspect and "
    "sentiment constraints of the query"
)


@dataclass
class RerankScores:
    scores: dict[str, dict[str, float]]  # qid -> doc_id -> P(yes)
    model_dir: str
    num_pairs: int
    max_length: int
    yes_token: str
    no_token: str


class QwenReranker:
    """Local cross-encoder; CPU or GPU via `device`."""

    def __init__(self, model_dir: str | Path, *, device: str = "cpu",
                 max_length: int = 512, batch_size: int = 16,
                 adapter_dir: str | Path | None = None, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_dir = str(model_dir)
        self._tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
        dtypes = {"auto": "auto", "float16": torch.float16, "float32": torch.float32,
                  "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError(f"unknown dtype: {dtype}")
        base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                    torch_dtype=dtypes[dtype])
        if adapter_dir is not None:  # fine-tuned LoRA reranker (D-028)
            from peft import PeftModel

            base = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True)
        self.adapter_dir = str(adapter_dir) if adapter_dir else None
        self._model = base.to(device).eval()
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        yes_ids = self._tok.encode("Yes", add_special_tokens=False)
        no_ids = self._tok.encode("No", add_special_tokens=False)
        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise ValueError(f"unexpected yes/no tokenization: {yes_ids} {no_ids}")
        self.yes_id, self.no_id = yes_ids[0], no_ids[0]

    def score_pairs(self, queries: list[str], documents: list[str],
                    *, instruction: str = DEFAULT_INSTRUCTION) -> list[float]:
        """P(Yes) for aligned query/document lists."""
        torch = self.torch
        scores: list[float] = []
        for start in range(0, len(queries), self.batch_size):
            qs = queries[start : start + self.batch_size]
            ds = documents[start : start + self.batch_size]
            prompts = [
                PREFIX
                + f"<|im_start|>user\n{instruction}\nQuery: {q}\nDocument: {d}\n"
                + SUFFIX
                for q, d in zip(qs, ds)
            ]
            enc = self._tok(prompts, return_tensors="pt", truncation=True,
                            max_length=self.max_length, padding=True).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits[:, -1, :]
            yes_no = torch.stack([logits[:, self.yes_id], logits[:, self.no_id]], dim=-1)
            probs = torch.softmax(yes_no, dim=-1)[:, 0]
            scores.extend(probs.tolist())
        return scores


def rerank_run(
    *,
    model_dir: str | Path,
    first_stage_run: dict[str, list[tuple[str, float]]],
    query_texts: dict[str, str],
    doc_texts: dict[str, str],
    top_k: int,
    instruction: str = DEFAULT_INSTRUCTION,
    device: str = "cpu",
    batch_size: int = 16,
    adapter_dir: str | Path | None = None,
    dtype: str = "auto",
) -> RerankScores:
    """Rerank top-k pools of a first-stage run with P(Yes) scoring."""
    rr = QwenReranker(model_dir, device=device, batch_size=batch_size,
                      adapter_dir=adapter_dir, dtype=dtype)
    out: dict[str, dict[str, float]] = {}
    pairs_q: list[str] = []
    pairs_d: list[str] = []
    owners: list[tuple[str, str]] = []
    for qid, ranked in first_stage_run.items():
        for doc_id, _ in list(ranked)[:top_k]:
            pairs_q.append(query_texts[qid])
            pairs_d.append(doc_texts[doc_id])
            owners.append((qid, doc_id))
    scores = rr.score_pairs(pairs_q, pairs_d, instruction=instruction)
    for (qid, doc_id), s in zip(owners, scores):
        out.setdefault(qid, {})[doc_id] = float(s)
    return RerankScores(scores=out, model_dir=str(model_dir), num_pairs=len(owners),
                        max_length=rr.max_length, yes_token="Yes", no_token="No")
