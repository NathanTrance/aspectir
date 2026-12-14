"""LoRA fine-tuning for Qwen3-Embedding backbones (T1/T2, P2).

Mirrors the preregistered protocol (docs/experiment_protocol.md):
- explicit grouped contrastive loss: 1 positive + K labeled negatives per
  query, NO unmasked in-batch negatives (need-level false-negative masking
  already applied at group construction);
- query side uses the model-card instruction, docs raw; last-token pooling
  with left padding; L2-normalized cosine; temperature 0.05;
- BF16 LoRA r32/α64/dropout .05 on attn+MLP projections; gradient
  checkpointing; checkpoints with atomic markers; resume verifies data hash;
- loss/VRAM/step-time are logged every `log_every` steps (pilot first!).

torch/transformers/peft imported lazily — CPU-only machines stay usable.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from aspectir.config import TrainingConfig
from aspectir.errors import FailedError
from aspectir.io_utils import canonical_json, atomic_write_text, now_iso, sha256_text
from aspectir.retrieval.dense import QWEN_QUERY_PREFIX

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def _torch():
    try:
        import torch

        return torch
    except ImportError as e:
        raise FailedError("torch not installed (GPU extra): pip install -e '.[gpu]'") from e


def embed_grad(model, tok, texts: list[str], *, is_query: bool, device: str,
               max_length: int = 256):
    """Differentiable last-token pooling embed (train mode).

    Left padding => every real sequence ends at the LAST column; pool there.
    (`mask.sum(-1)-1` would point into/before real text once padding exists.)
    """
    torch = _torch()
    prefix = QWEN_QUERY_PREFIX if is_query else ""
    enc = tok([prefix + t for t in texts], return_tensors="pt", truncation=True,
              max_length=max_length, padding=True,
              padding_side="left").to(device)
    out = model(**enc, output_hidden_states=True)
    hidden = out.hidden_states[-1]
    rows = hidden[:, -1, :]  # last column == last real token under left padding
    return torch.nn.functional.normalize(rows.float(), dim=-1)


@dataclass
class TrainArtifactMeta:
    run_id: str
    config: dict
    data_hashes: dict[str, str]
    started: str
    device: str = ""
    steps: int = 0
    trainable_params: int = 0
    total_params: int = 0


def load_model_local(model_path: str, *, dtype: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not Path(model_path).exists():
        raise FailedError(f"model path missing: {model_path} (offline contract: local dirs only)")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch = _torch()
    ttype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=ttype)
    return model.to(device), tok


def build_lora(model, cfg: TrainingConfig):
    from peft import LoraConfig, get_peft_model

    peft_model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", task_type="FEATURE_EXTRACTION", target_modules=TARGET_MODULES,
    ))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    if trainable == 0:
        raise FailedError(f"LoRA matched zero parameters; target_modules={TARGET_MODULES}")
    return peft_model, {"trainable_params": trainable, "total_params": total}


def load_groups(prepared_dir: str | Path, dataset: str, corpus: dict[str, str],
                groups_file: str = "groups.jsonl") -> list[dict]:
    path = Path(prepared_dir) / dataset / "train" / groups_file
    if not path.exists():
        raise FailedError(f"training groups missing: {path}")
    groups = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    resolved = []
    for g in groups:
        negs = [corpus[n["doc_id"]] for n in g["negatives"] if n["doc_id"] in corpus]
        if g["positive_doc_id"] in corpus and negs:
            resolved.append({"query_id": g["query_id"], "positive": corpus[g["positive_doc_id"]],
                             "negatives": negs})
    return resolved


def groups_data_hash(groups: list[dict], model_path: str, seed: int) -> str:
    payload = [(g["query_id"], len(g["negatives"]), sha256_text(g["positive"])[:12])
               for g in groups]
    return sha256_text(canonical_json({"payload": payload, "model": model_path, "seed": seed}))


def train(
    *,
    cfg: TrainingConfig,
    run_id: str,
    prepared_dir: str | Path,
    dataset: str,
    corpus: dict[str, str],
    queries_by_id: dict[str, str],
    seed: int = 42,
    device: str | None = None,
    dry_run: bool = False,
    run_dir: str | Path | None = None,
    max_steps: int | None = None,
    log_every: int = 10,
) -> dict:
    torch = _torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(run_dir) if run_dir else Path("runs") / "train" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    groups = load_groups(prepared_dir, dataset, corpus, groups_file=cfg.groups_file)
    if not groups:
        raise FailedError("no resolvable training groups")
    # Matched-budget contract: only keep groups that can supply the full K
    # negatives. (First runs collapsed K to 1 via a global min — D-018.)
    k_target = cfg.explicit_negatives_per_group
    before = len(groups)
    groups = [g for g in groups if len(g["negatives"]) >= k_target]
    if not groups:
        raise FailedError(f"no groups with >= {k_target} negatives; lower K or remine")
    k_keep = k_target
    for g in groups:
        g["query_text"] = queries_by_id.get(g["query_id"]) or g["query_id"]
    data_hash = groups_data_hash(groups, cfg.model_path, seed)

    meta = TrainArtifactMeta(run_id=run_id, config=cfg.model_dump(),
                             data_hashes={"groups": data_hash}, started=now_iso(),
                             device=device)
    if dry_run:
        return {"status": "DRY-RUN", "groups": len(groups), "groups_dropped": before - len(groups),
                "k": k_keep, "device": device, "data_hash": data_hash, "lora_r": cfg.lora_r}

    torch.manual_seed(seed)
    dtype = "float32" if device == "cpu" else cfg.torch_dtype
    base, tok = load_model_local(cfg.model_path, dtype=dtype, device=device)
    model, lora_meta = build_lora(base, cfg)
    meta.trainable_params = lora_meta["trainable_params"]
    meta.total_params = lora_meta["total_params"]
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    rng = random.Random(seed)
    micro, accum = cfg.microbatch_groups, cfg.grad_accumulation
    total_steps = max_steps or max(1, math.ceil(len(groups) / (micro * accum))) * cfg.epochs

    checkpoint_state = run_dir / "checkpoint_state.json"
    start_step = 0
    if checkpoint_state.exists():
        state = json.loads(checkpoint_state.read_text())
        if state.get("data_hash") != data_hash:
            raise FailedError("resume refused: data hash changed since checkpoint "
                              "(start a new run instead of mutating)")
        from peft import PeftModel

        fresh_base, _ = load_model_local(cfg.model_path, dtype=dtype, device=device)
        model = PeftModel.from_pretrained(fresh_base, run_dir / "adapter_latest",
                                          local_files_only=True).to(device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
        saved = {k: v for k, v in {
            "state": {
                int(pid): {k2: (torch.tensor(v2) if isinstance(v2, list) else v2)
                           for k2, v2 in s.items()}
                for pid, s in state["optimizer_state"].items()
            },
            "param_groups": state["param_groups"],
        }.items()}
        opt.load_state_dict(saved)
        start_step = state["step"]
        meta.steps = start_step
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

    def save_checkpoint(step: int) -> None:
        model.save_pretrained(str(run_dir / "adapter_latest"))
        sd = opt.state_dict()
        serializable_state = {
            pid: {k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                  for k, v in s.items()}
            for pid, s in sd["state"].items()
        }
        atomic_write_text(checkpoint_state, json.dumps({
            "step": step, "data_hash": data_hash,
            "optimizer_state": serializable_state,
            "param_groups": sd["param_groups"],
        }))
        atomic_write_text(run_dir / "_SUCCESS_CHECKPOINT", f"{step}\n{now_iso()}\n")

    model.train()
    curve: list[dict] = []
    step = start_step
    order = list(range(len(groups)))
    t_start = time.time()
    peak_mem = 0.0
    stop = False
    while not stop:
        rng.shuffle(order)
        for gi in range(0, len(order), micro * accum):
            if step >= total_steps:
                stop = True
                break
            opt.zero_grad()
            losses = []
            for b in range(accum):
                idxs = order[gi + b * micro : gi + (b + 1) * micro]
                if not idxs:
                    continue
                batch = [groups[i] for i in idxs]
                q_texts = [g["query_text"] for g in batch]
                p_texts = [g["positive"] for g in batch]
                n_texts = [g["negatives"][:k_keep] for g in batch]
                qv = embed_grad(model, tok, q_texts, is_query=True, device=device,
                                max_length=cfg.max_length)
                pv = embed_grad(model, tok, p_texts, is_query=False, device=device,
                                max_length=cfg.max_length)
                flat_n = [t for grp in n_texts for t in grp]
                nv_flat = embed_grad(model, tok, flat_n, is_query=False, device=device,
                                     max_length=cfg.max_length)
                nv = nv_flat.view(len(batch), k_keep, -1)
                pos = (qv * pv).sum(-1) / cfg.temperature
                neg = torch.einsum("bd,bkd->bk", qv, nv) / cfg.temperature
                logits = torch.cat([pos.unsqueeze(1), neg], dim=1)
                loss = -torch.log_softmax(logits.float(), dim=1)[:, 0].mean()
                (loss / accum).backward()
                losses.append(float(loss.item()))
            opt.step()
            step += 1
            meta.steps = step
            if device.startswith("cuda"):
                peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)
            if step % log_every == 0 or step == total_steps:
                row = {"step": step, "loss": round(sum(losses) / max(1, len(losses)), 6),
                       "lr": cfg.lr, "peak_gb": round(peak_mem, 2),
                       "sec": round(time.time() - t_start, 1)}
                curve.append(row)
                (run_dir / "training_curve.json").write_text(json.dumps(curve, indent=1))
                (run_dir / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
        if step >= total_steps:
            stop = True

    save_checkpoint(step)
    atomic_write_text(run_dir / "metrics_train.json", json.dumps({
        "steps": step, "final_loss": curve[-1]["loss"] if curve else None,
        "peak_gpu_gb": round(peak_mem, 2), "wall_sec": round(time.time() - t_start, 1),
    }, indent=2))
    return {"status": "SUCCESS", "run_dir": str(run_dir), "steps": step,
            "groups": len(groups), "final_loss": curve[-1]["loss"] if curve else None,
            "peak_gpu_gb": round(peak_mem, 2)}
