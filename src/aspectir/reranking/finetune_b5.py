"""Fine-tune the generic reranker (B5) on gold qrel positives + topical negatives.

Training signal: the OFFICIAL Qwen3-Reranker judge prompt; the model must
emit the single token "Yes" for (query, relevant-doc) and "No" for
(query, negative-doc) — cross-entropy on that one answer-token position.
LoRA r32/α64 (same recipe as the embedding trainer). Supervision: matched T1
group files (train split only). Never sees dev/test. Two objectives:
pointwise Yes/No cross-entropy, and a pairwise grouped softmax over Yes−No
margins. Both lose to the untrained reranker on dev (D-028).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and provide "
    'Instructing and Explanation. The response format is as follow: "Instructing and Explanation for your '
    'judgement"\nJudgement: "{{Yes or No}}"\n<|im_end|>\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n"
JUDGE_INSTRUCTION = (
    "Given a search query, retrieve passages that satisfy ALL aspect and "
    "sentiment constraints of the query"
)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def build_pairs(groups_file: str | Path, queries_file: str | Path,
                corpus_dir: str | Path, *, max_neg_per_group: int = 4) -> list[dict]:
    qid_text = {json.loads(l)["query_id"]: json.loads(l)["text"]
                for l in open(queries_file, encoding="utf-8") if l.strip()}
    doc_text: dict[str, str] = {}
    corpus_dirs = [Path(corpus_dir)]
    corpus_dirs += sorted(Path(corpus_dir).glob("*/"))  # accept dataset root OR split dir
    for f in [p / "corpus.jsonl" for p in corpus_dirs if (p / "corpus.jsonl").exists()]:
        for l in open(f, encoding="utf-8"):
            d = json.loads(l)
            doc_text[d["doc_id"]] = d["text"]
    pairs = []
    for l in open(groups_file, encoding="utf-8"):
        g = json.loads(l)
        q = qid_text.get(g["query_id"])
        if not q:
            continue
        pos = doc_text.get(g["positive_doc_id"])
        if pos:
            pairs.append({"query": q, "doc": pos, "answer": "Yes"})
        for n in g["negatives"][:max_neg_per_group]:
            neg = doc_text.get(n["doc_id"])
            if neg:
                pairs.append({"query": q, "doc": neg, "answer": "No"})
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--groups-file", required=True)
    ap.add_argument("--queries-file", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accumulation", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss", choices=["pointwise", "pairwise"], default="pointwise",
                    help="pointwise: CE on Yes/No token. pairwise: grouped softmax — "
                         "positive's Yes-logit must beat each negative's (ranking-aware).")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16",
                    help="bfloat16 default; use float32/float16 on GPUs without bfloat16")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    torch.manual_seed(args.seed)
    random.Random(args.seed)

    pairs = build_pairs(args.groups_file, args.queries_file, args.corpus_dir)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = int(0.04 * len(pairs))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(json.dumps({"train": len(train_pairs), "val": len(val_pairs)}))

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=dtype,
    ).to(device)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGET_MODULES))
    model.print_trainable_parameters()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    def encode_batch(batch):
        prompts = [
            PREFIX
            + f"<|im_start|>user\n{JUDGE_INSTRUCTION}\nQuery: {p['query']}\nDocument: {p['doc']}\n"
            + SUFFIX + p["answer"]
            for p in batch
        ]
        enc = tok(prompts, return_tensors="pt", truncation=True,
                  max_length=args.max_length, padding=True).to(device)
        # answer token is the LAST real token (left padding); everything else ignored
        labels = torch.full_like(enc["input_ids"], -100)
        lengths = enc["attention_mask"].sum(dim=1)
        for row, ln in enumerate(lengths):
            last = int(ln.item()) - 1  # left padding -> last non-pad == final token
            labels[row, last] = enc["input_ids"][row, last]
        return enc, labels

    def yes_no_margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Per-example (yes_logits - no_logits) at the supervised position.
        fp32; shape (B,). Valid for ranking (monotone in P(Yes))."""
        shift = labels[:, 1:]
        pos = (shift != -100).float().argmax(dim=1)  # answer index in shifted seq
        rows = torch.arange(logits.size(0), device=logits.device)
        at = logits[rows, pos, :].float()
        return at[:, yes_id] - at[:, no_id]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    if args.loss == "pairwise":
        # train units: groups {query, pos, negs[:4]} -> softmax(pos-margin, neg-margins)
        groups: list[dict] = [json.loads(l) for l in open(args.groups_file, encoding="utf-8")
                              if l.strip()]
        gtext = {json.loads(l)["query_id"]: json.loads(l)["text"]
                 for l in open(args.queries_file, encoding="utf-8") if l.strip()}
        dtext = {}
        cd = Path(args.corpus_dir)
        for f in [cd / "corpus.jsonl"] + list(cd.glob("*/corpus.jsonl")):
            if f.exists():
                for l in open(f, encoding="utf-8"):
                    d = json.loads(l)
                    dtext[d["doc_id"]] = d["text"]
        units = []
        for g in groups:
            q = gtext.get(g["query_id"])
            pos = dtext.get(g["positive_doc_id"])
            negs = [dtext[n["doc_id"]] for n in g["negatives"][:4] if n["doc_id"] in dtext]
            if q and pos and negs:
                units.append({"query": q, "pos": pos, "negs": negs})
        rng.shuffle(units)
        n_val = max(1, int(0.04 * len(units)))
        val_units, train_units = units[:n_val], units[n_val:]
        print(json.dumps({"train_groups": len(train_units), "val_groups": len(val_units)}))

        def unit_batch(u):
            flat = ([{"query": u["query"], "doc": u["pos"], "answer": "Yes"}]
                    + [{"query": u["query"], "doc": d, "answer": "No"} for d in u["negs"]])
            return flat

        def val_loss():
            model.eval()
            tot = n = 0
            with torch.no_grad():
                for u in val_units:
                    enc, labels = encode_batch(unit_batch(u))
                    margin = yes_no_margin(model(**enc).logits, labels)
                    # P(pos beats all negs) under softmax over margins
                    tot += (-margin[0] + torch.logsumexp(margin, dim=0)).item()
                    n += 1
            model.train()
            return tot / max(n, 1)

        model.train()
        t0 = time.time()
        step = 0
        for epoch in range(args.epochs):
            for st in range(0, len(train_units), args.batch_size):
                chunk = train_units[st : st + args.batch_size]
                if not chunk:
                    continue
                flat = [p for u in chunk for p in unit_batch(u)]
                enc, labels = encode_batch(flat)
                margins = yes_no_margin(model(**enc).logits, labels)
                losses = []
                idx = 0
                for u in chunk:
                    k = 1 + len(u["negs"])
                    m = margins[idx : idx + k]
                    losses.append(-m[0] + torch.logsumexp(m, dim=0))
                    idx += k
                loss = torch.stack(losses).mean()
                (loss / args.grad_accumulation).backward()
                if (st // args.batch_size + 1) % args.grad_accumulation == 0 or st + args.batch_size >= len(train_units):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad()
                    step += 1
                    if step % 10 == 0:
                        vl = val_loss()
                        log.append({"step": step, "train_loss": round(loss.item(), 4),
                                    "val_group_loss": round(vl, 4)})
                        print(json.dumps(log[-1]), flush=True)
    else:
        def val_loss():
            model.eval()
            tot = n = 0
            with torch.no_grad():
                for st in range(0, len(val_pairs), args.batch_size):
                    enc, labels = encode_batch(val_pairs[st : st + args.batch_size])
                    logits = model(**enc).logits
                    shift_logits = logits[:, :-1].float()
                    shift_labels = labels[:, 1:]
                    loss = torch.nn.functional.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
                    tot += loss.item()
                    n += (shift_labels != -100).sum().item()
            model.train()
            return tot / max(n, 1)

        model.train()
        t0 = time.time()
        for epoch in range(args.epochs):
            for st in range(0, len(train_pairs), args.batch_size):
                enc, labels = encode_batch(train_pairs[st : st + args.batch_size])
                logits = model(**enc).logits
                shift_logits, shift_labels = logits[:, :-1].float(), labels[:, 1:]
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1), ignore_index=-100)
                (loss / args.grad_accumulation).backward()
                if (st // args.batch_size + 1) % args.grad_accumulation == 0 or st + args.batch_size >= len(train_pairs):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad()
                    step += 1
                    if step % 10 == 0:
                        vl = val_loss()
                        log.append({"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(vl, 5)})
                        print(json.dumps(log[-1]), flush=True)
    model.save_pretrained(str(out_dir / "adapter_latest"))
    (out_dir / "finetune_meta.json").write_text(json.dumps({
        "steps": step, "loss": args.loss,
        "train_pairs": len(train_pairs) if args.loss == "pointwise" else len(train_units),
        "val_pairs": len(val_pairs) if args.loss == "pointwise" else len(val_units),
        "val_loss_final": log[-1].get("val_loss", log[-1].get("val_group_loss")) if log else None,
        "yes_id": yes_id, "no_id": no_id, "wall_sec": round(time.time() - t0, 1),
    }, indent=2))
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=1))
    print("saved ->", out_dir / "adapter_latest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
