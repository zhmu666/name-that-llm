"""Official CSV, frozen EXP-001 split and right-padded Qwen inputs."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from q1_acceptance import EOS, INPUT, require

MAX_LENGTH = 448


def load_split(manifest, train_csv):
    spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if train_csv is None:
        candidates = sorted(p for p in INPUT.rglob("train.csv") if "name-that-llm" in p.parts)
        require(len(candidates) == 1, f"Specify --train-csv; found {candidates}")
        train_csv = candidates[0]
    path = Path(train_csv)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == spec["data"]["train.csv"],
            "Official train.csv hash differs from EXP-001.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {label: i for i, label in enumerate(spec["labels"])}
    validation_groups = set(spec["validation_groups"])
    train, valid = [], []
    for row in rows:
        (valid if row["prompt_id"] in validation_groups else train).append(row)
    require(len(train) == 2159 and len(valid) == 540 and len(labels) == 18,
            "Unexpected official split or labels.")
    require(len({row["id"] for row in rows}) == len(rows)
            and not ({row["prompt_id"] for row in train} & {row["prompt_id"] for row in valid})
            and {row["prompt_id"] for row in valid} == validation_groups
            and all({row["model"] for row in fold} == set(labels) for fold in (train, valid)),
            "Split IDs, prompt groups or label coverage do not match EXP-001.")
    return train, valid, labels


class Answers(Dataset):
    def __init__(self, rows, labels, tokenizer):
        require(tokenizer.convert_tokens_to_ids("<|endoftext|>") == EOS, "Wrong EOS token mapping.")
        self.rows = rows
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ids = self.tokenizer(row["text"], add_special_tokens=False, truncation=True,
                             max_length=MAX_LENGTH - 1)["input_ids"]
        return ids + [EOS], self.labels[row["model"]]


def collate(examples):
    width = max(len(ids) for ids, _ in examples)
    require(width <= MAX_LENGTH, "Input exceeds token limit.")
    tokens = torch.full((len(examples), width), EOS, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    for i, (ids, _) in enumerate(examples):
        require(bool(ids) and ids[-1] == EOS, "Missing appended EOS.")
        tokens[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
    return tokens, mask, torch.tensor([label for _, label in examples])
