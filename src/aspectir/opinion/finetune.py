"""Fine-tune the NLI opinion scorer on gold train annotations.

Full fine-tune (the model has ~0.14B parameters: minutes on one GPU, slow but
possible on CPU). Recipe and results: docs/decisions.md D-027.
Label ids come from the model's own label2id (config-driven, never hardcoded);
saved model keeps the config so `LocalNLIScorer`/`entailment_index` load it
unchanged. Train-split supervision only; 5% train-internal validation split
(dev/test annotations are NEVER touched here).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path


def load_label_map(model_dir: str) -> dict[str, int]:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    l2i = cfg.get("label2id")
    if l2i and "entailment" in l2i and "contradiction" in l2i:
        return {k: int(v) for k, v in l2i.items()}
    id2l = {int(k): v.lower() for k, v in cfg["id2label"].items()}
    return {v: k for k, v in id2l.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    label_map = load_label_map(args.model_dir)
    ent_id, con_id = label_map["entailment"], label_map["contradiction"]

    class Pairs(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return self.rows[i]

    rows = [json.loads(l) for l in open(args.train_file, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True).to(device)

    def encode_batch(batch):
        enc = tok([r["premise"] for r in batch], [r["hypothesis"] for r in batch],
                  truncation=True, max_length=args.max_length, padding=True,
                  return_tensors="pt").to(device)
        labels = torch.tensor([ent_id if r["label"] == "entailment" else con_id
                               for r in batch]).to(device)
        return enc, labels

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = (len(train_rows) // args.batch_size + 1) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    def evaluate():
        model.eval()
        tot = correct = 0
        loss_sum = 0.0
        with torch.no_grad():
            for st in range(0, len(val_rows), args.batch_size):
                batch = val_rows[st : st + args.batch_size]
                enc, labels = encode_batch(batch)
                logits = model(**enc).logits
                loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
                correct += (logits.argmax(-1) == labels).sum().item()
                tot += len(batch)
        return loss_sum / tot, correct / tot

    model.train()
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        for st in range(0, len(train_rows), args.batch_size):
            batch = train_rows[st : st + args.batch_size]
            enc, labels = encode_batch(batch)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                val_loss, val_acc = evaluate()
                log.append({"step": step, "train_loss": round(loss.item(), 4),
                            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)})
                print(json.dumps(log[-1]), flush=True)
                model.train()
    final_loss, final_acc = evaluate()
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    meta = {"steps": step, "epochs": args.epochs, "final_val_loss": round(final_loss, 4),
            "final_val_acc": round(final_acc, 4), "train_examples": len(train_rows),
            "val_examples": len(val_rows), "wall_sec": round(time.time() - t0, 1),
            "label_map": label_map, "source": "mams_acsa train split only"}
    (out_dir / "finetune_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
