"""Run the fixed ten-update Q2 check with torchrun --nproc-per-node=2."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import gc
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.functional import cross_entropy
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import AutoTokenizer

from q1_acceptance import EOS, LAYERS, inspect_model, require
from q2_data import Answers, MAX_LENGTH, collate, load_split
from q2_model import FEATURE_LAYERS, LORA, QwenClassifier, load_backbone

SEED = 42
STEPS = 10
ACCUMULATION = 8
LORA_LR = 1e-4
HEAD_LR = 1e-3


def optimizer_for(model):
    groups = model.trainable_groups()
    return torch.optim.AdamW([
        {"params": groups["lora"], "lr": LORA_LR},
        {"params": groups["norms"] + groups["classifier"], "lr": HEAD_LR},
    ])


def trainable(model):
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def report_grads(model):
    for group, params in model.trainable_groups().items():
        require(all(p.grad is not None for p in params), f"Missing {group} gradient.")
        magnitude = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        require(magnitude > 0 and magnitude < float("inf"), f"Invalid {group} gradient: {magnitude}")
        print(f"{group} gradient norm: {magnitude:.6g}", flush=True)
    checksum = hashlib.sha256()
    for p in trainable(model).values():
        checksum.update(p.grad.detach().cpu().numpy().tobytes())
    checksums = [None, None]
    dist.all_gather_object(checksums, checksum.hexdigest())
    require(checksums[0] == checksums[1], "DDP gradients differ between ranks.")


def move(batch, device):
    return tuple(t.to(device) for t in batch)


@torch.no_grad()
def logits(model, batch):
    ids, mask, _ = batch
    with torch.autocast("cuda", dtype=torch.float16):
        result = model(ids, mask)
    require(result.shape == (ids.size(0), 18) and bool(result.isfinite().all()), "Invalid classifier logits.")
    return result.float()


def evaluate(model, valid, rank, device):
    model.eval()
    loader = DataLoader(Subset(valid, range(rank, len(valid), 2)), batch_size=1, collate_fn=collate)
    counts = torch.zeros(324, dtype=torch.long, device=device)
    for batch in loader:
        batch = move(batch, device)
        prediction = logits(model, batch).argmax(-1)
        counts.scatter_add_(0, batch[2] * 18 + prediction, torch.ones_like(prediction))
    dist.all_reduce(counts)
    matrix = counts.reshape(18, 18)
    require(int(matrix.sum()) == 540 and bool((matrix.sum(1) > 0).all()), "Invalid validation coverage.")
    return {"rows": int(matrix.sum()), "balanced_accuracy": float((matrix.diag() / matrix.sum(1)).mean()),
            "accuracy": float(matrix.diag().sum() / matrix.sum())}


def save_checkpoint(path, model, optimizer, scaler, config, progress, device):
    rng = {"python": random.getstate(), "torch": torch.get_rng_state(),
           "cuda": torch.cuda.get_rng_state(device)}
    states = [None, None]
    dist.all_gather_object(states, rng)
    if dist.get_rank() == 0:
        payload = {
            "weights": {key: p.detach().cpu() for key, p in trainable(model).items()},
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "config": config, "progress": progress, "rng": states,
        }
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
    dist.barrier()


def restore_checkpoint(path, model, optimizer, scaler, config, rank, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(payload["config"] == config, "Checkpoint configuration or labels differ.")
    params = trainable(model)
    require(params.keys() == payload["weights"].keys(), "Checkpoint trainable keys differ.")
    with torch.no_grad():
        for key, p in params.items():
            saved = payload["weights"][key]
            require(saved.shape == p.shape and saved.dtype == p.dtype, f"Invalid checkpoint tensor: {key}")
            p.copy_(saved)
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    rng = payload["rng"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"], device)
    return payload["progress"]


def run(args, rank, device):
    root, _, _ = inspect_model(args.model_dir)
    train_rows, valid_rows, labels = load_split(args.manifest, args.train_csv)
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    train = Answers(train_rows, labels, tokenizer)
    valid = Answers(valid_rows, labels, tokenizer)
    probe = move(collate([valid[0]]), device)
    first, second = sorted((valid[i] for i in range(18)), key=lambda item: len(item[0]))[::17]
    padded = move(collate([first, second]), device)
    mask = padded[1]
    eos = padded[0][torch.arange(2, device=device), mask.sum(1) - 1]
    require(bool((eos == EOS).all()) and bool((mask == 0).any()), "Right-padding EOS check failed.")
    print(f"rank={rank} {torch.cuda.get_device_name(device)} model={root} official split={len(train)}/{len(valid)}", flush=True)

    model = QwenClassifier(load_backbone(root, rank), device)
    params = trainable(model)
    # Avoid broadcasting frozen packed NF4 weights. Both ranks loaded identical source weights.
    with torch.no_grad():
        for param in params.values():
            dist.broadcast(param, src=0)
    ddp = DistributedDataParallel(model, device_ids=[rank], init_sync=False, broadcast_buffers=False)
    optimizer = optimizer_for(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    sampler = DistributedSampler(train, shuffle=True, seed=SEED, drop_last=True)
    sampler.set_epoch(0)
    loader = DataLoader(train, sampler=sampler, batch_size=1, collate_fn=collate,
                        generator=torch.Generator().manual_seed(SEED))
    batches = iter(loader)
    config = {"model": str(root), "labels": labels, "layers": LAYERS, "readout_layers": FEATURE_LAYERS,
              "max_length": MAX_LENGTH, "eos": EOS, "quantization": "NF4 double quant FP16",
              "lora": LORA, "head_dropout": 0.1, "seed": SEED, "steps": STEPS,
              "accumulation": ACCUMULATION, "world_size": 2, "micro_batch": 1,
              "lr": {"lora": LORA_LR, "head": HEAD_LR}, "gradient_checkpointing": "non-reentrant"}
    progress = {"updates": 0, "microbatches": 0, "epoch": 0}
    if args.resume is not None:
        progress = restore_checkpoint(args.resume, model, optimizer, scaler, config, rank, device)
        for _ in islice(batches, progress["microbatches"]):
            pass

    model.eval()
    padded_logits = logits(model, padded)[0]
    single_logits = logits(model, move(collate([first]), device))[0]
    torch.testing.assert_close(padded_logits, single_logits, rtol=0.03, atol=0.06)
    print(f"rank={rank} FUSION_HEAD_PADDING_PASS", flush=True)
    ddp.train()
    initial = {key: p.detach().clone() for key, p in params.items()}
    torch.cuda.reset_peak_memory_stats(device)
    durations = []
    while progress["updates"] < STEPS:
        window = [move(next(batches), device) for _ in range(ACCUMULATION)]
        started = perf_counter()
        for attempt in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss_total = torch.zeros((), device=device)
            for micro, (ids, attention, targets) in enumerate(window):
                sync = nullcontext() if micro == ACCUMULATION - 1 else ddp.no_sync()
                with sync:
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = cross_entropy(ddp(ids, attention), targets)
                    require(bool(loss.isfinite()), f"Non-finite loss at update {progress['updates'] + 1}.")
                    loss_total += loss.detach() / ACCUMULATION
                    scaler.scale(loss / ACCUMULATION).backward()

            scaler.unscale_(optimizer)
            finite = torch.stack([p.grad.isfinite().all() for p in params.values()]).all()
            if bool(finite) and not durations:
                report_grads(model)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            print(f"rank={rank} FP16 overflow; retrying same update with scale={scaler.get_scale()}", flush=True)
        else:
            raise RuntimeError("Eight consecutive FP16 overflows during one update.")

        dist.all_reduce(loss_total, op=dist.ReduceOp.AVG)
        torch.cuda.synchronize(device)
        progress["updates"] += 1
        progress["microbatches"] += ACCUMULATION
        elapsed = perf_counter() - started
        durations.append(elapsed)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        reserved = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"rank={rank} update={progress['updates']} loss={loss_total.item():.6f} "
              f"seconds={elapsed:.3f} peak_allocated_gib={peak:.3f} peak_reserved_gib={reserved:.3f}", flush=True)

    if durations:
        changed = {id(p) for key, p in params.items() if not torch.equal(p, initial[key])}
        require(all(any(id(p) in changed for p in group) for group in model.trainable_groups().values()),
                "A trainable parameter group did not update.")
    require(all(p.grad is None for p in model.parameters() if not p.requires_grad), "Frozen base received gradients.")
    print(f"rank={rank} DDP_BACKWARD_UPDATES_PASS", flush=True)

    val = evaluate(model, valid, rank, device)
    before = logits(model, probe).cpu()
    stats = {"rank": rank, "gpu": torch.cuda.get_device_name(device), "step_seconds": durations,
             "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
    per_rank = [None, None]
    dist.all_gather_object(per_rank, stats)
    checkpoint = args.output / "q2_checkpoint.pt"
    save_checkpoint(checkpoint, model, optimizer, scaler, config, progress, device)

    del ddp, model, optimizer, scaler, params, initial
    gc.collect()
    torch.cuda.empty_cache()
    restored = QwenClassifier(load_backbone(root, rank), device)
    restored_optimizer = optimizer_for(restored)
    restored_scaler = torch.amp.GradScaler("cuda")
    saved_progress = restore_checkpoint(checkpoint, restored, restored_optimizer, restored_scaler, config, rank, device)
    require(saved_progress == progress, "Restored progress differs.")
    restored.eval()
    after = logits(restored, probe).cpu()
    torch.testing.assert_close(after, before, rtol=1e-3, atol=1e-3)
    print(f"rank={rank} CHECKPOINT_RESTORE_PASS max_logit_delta={(after - before).abs().max().item():.8g}", flush=True)
    dist.barrier()
    if rank == 0:
        result = {"result": "Q2_ACCEPTANCE_PASS", "progress": progress, "evaluation": val, "per_rank": per_rank}
        (args.output / "q2_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        print("Q2_ACCEPTANCE_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-dir")
    parser.add_argument("--train-csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    require(int(os.environ["WORLD_SIZE"]) == 2 and torch.cuda.device_count() == 2
            and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), "Q2 requires DDP on two T4s.")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.manual_seed(SEED + rank)
    random.seed(SEED + rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        run(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
