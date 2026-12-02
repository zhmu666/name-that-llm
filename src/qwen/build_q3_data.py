"""Build the offline QWEN-001 Q3 candidate pool from the original local inputs."""

from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from q3_rules import TRAIN_INFORMED, classify, license_for

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/external/raw"
OPEN = RAW / "open-pool"
PROXY = RAW / "benchmarks-proxy"
REPORT = ROOT / "experiments/QWEN-001"
FINAL = ROOT / "data/external/processed/qwen001_external_train.parquet"
SEED = 42
TARGET = 10_000
WORD = re.compile(r"\w+")
PROMPT_TAIL = re.compile(r"\bwrite a single paragraph of about \d+ words, with no title or headings\.?\s*$", re.I)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows, fields):
    with (REPORT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def shingles(text, width):
    words = WORD.findall(text.casefold())
    return set(zip(*(words[i:] for i in range(width))))


def make_index(sets, max_frequency):
    index = defaultdict(list)
    for key, grams in sets.items():
        for gram in grams:
            index[gram].append(key)
    return {gram: keys for gram, keys in index.items() if len(keys) <= max_frequency}


def nearby(grams, targets, index, minimum, jaccard, containment=None):
    hits = Counter(key for gram in grams for key in index.get(gram, ()))
    for key, count in hits.items():
        if count < minimum:
            continue
        other = targets[key]
        shared = len(grams & other)
        if shared / len(grams | other) >= jaccard or (
            containment is not None and shared / min(len(grams), len(other)) >= containment
        ):
            yield key


def ingest(inputs, prompt_table):
    for source, path in inputs.items():
        if path.suffix == ".parquet":
            records = (row for batch in pq.ParquetFile(path).iter_batches(batch_size=4096)
                       for row in batch.to_pylist())
        else:
            records = iter(read_csv(path))
        for ordinal, row in enumerate(records, 1):
            row["source"] = source
            row["source_row"] = ordinal
            row["raw_id"] = row.get("id") or f"record:{ordinal}"
            row["audit_id"] = f"{source}:{row['raw_id']}"
            if source == "benchmarks-proxy":
                row["source_dataset"] = "zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations"
                row["source_file"] = path.name
                row["prompt_id"] = f"{row['bank']}:{row['prompt_id']}"
                prompt = row.get("request")
            else:
                row["prompt_id"] = row.get("prompt_canon") or row.get("prompt_group")
                prompt = prompt_table.get(row.get("prompt_canon"))
            row["prompt_norm"] = normalize(PROMPT_TAIL.sub("", prompt or "")).casefold()
            yield row


def select(pool, labels):
    rng = random.Random(SEED)
    limit, extra = divmod(TARGET, len(labels))
    selected = []
    by_label = defaultdict(list)
    for row in pool:
        by_label[row["model"]].append(row)
    for i, label in enumerate(labels):
        items = sorted(by_label[label], key=lambda r: r["audit_id"])
        if not items:
            continue
        bounds = np.quantile([r["text_length"] for r in items], [.25, .5, .75])
        bins = defaultdict(list)
        for row in items:
            length_bin = int(np.searchsorted(bounds, row["text_length"], side="right"))
            bins[row["source_dataset"], length_bin].append(row)
        for values in bins.values():
            rng.shuffle(values)
        queues = {k: deque(v) for k, v in bins.items()}
        source_counts, length_counts = Counter(), Counter()
        order = sorted(queues)
        rng.shuffle(order)
        for _ in range(min(len(items), limit + (i < extra))):
            key = min((k for k in order if queues[k]),
                      key=lambda k: (source_counts[k[0]], length_counts[k[1]]))
            selected.append(queues[key].popleft())
            source_counts[key[0]] += 1
            length_counts[key[1]] += 1
    return selected


def lengths(values):
    if not values:
        return {key: "" for key in ("min_chars", "p25_chars", "median_chars", "p75_chars", "p95_chars", "max_chars")}
    return dict(zip(("min_chars", "p25_chars", "median_chars", "p75_chars", "p95_chars", "max_chars"),
                    map(float, np.quantile(values, [0, .25, .5, .75, .95, 1]))))


def main():
    inputs = {"open-pool": OPEN / "ntl_open_pool.parquet",
              "benchmarks-proxy": PROXY / "ntl_proxy_generations.csv",
              "gemini37-unverified": OPEN / "gemini37_unverified.parquet"}
    official_path = ROOT / "data/raw/train.csv"
    split_path = ROOT / "experiments/EXP-001/local-kaggle-parity-metrics.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert sha_file(official_path) == split["data"]["train.csv"], "Official CSV differs from EXP-001"
    official = read_csv(official_path)
    labels = split["labels"]
    assert len(labels) == 18 and set(labels) == {row["model"] for row in official}
    label_ids = {label: i for i, label in enumerate(labels)}
    validation_ids = {r["id"] for r in official if r["prompt_id"] in split["validation_groups"]}
    assert len(validation_ids) == 540
    exact_official = defaultdict(set)
    official_grams = {}
    for row in official:
        clean = normalize(row["text"])
        exact_official[digest(clean)].add(row["id"])
        official_grams[row["id"]] = shingles(clean, 5)
    answer_index = make_index(official_grams, 20)

    protocol_path = OPEN / "source_protocol.csv"
    license_path = OPEN / "sources.csv"
    removed_path = OPEN / "removed_rows.csv"
    prompt_path = OPEN / "prompts.parquet"
    proxy_meta = PROXY / "dataset-metadata.json"
    protocols = {r["source_dataset"]: r for r in read_csv(protocol_path)}
    licenses = {r["source_dataset"]: r["source_license"] for r in read_csv(license_path)}
    removed = defaultdict(set)
    for entry in read_csv(removed_path):
        removed[entry["id"]].add(entry["reason"])
    proxy_license = json.loads(proxy_meta.read_text(encoding="utf-8"))["info"]["licenses"][0]["name"]
    prompts = {r["prompt_canon"]: r["prompt_text"] for r in pq.read_table(prompt_path).to_pylist()}
    rows = []
    hashes = defaultdict(list)
    prompt_sources = defaultdict(set)
    prompt_labels = defaultdict(set)
    prompt_counts = Counter()
    overlap = Counter()
    for row in ingest(inputs, prompts):
        source, label = row["source"], row["model"]
        clean = normalize(row["text"])
        text_hash = digest(clean) if clean else ""
        tier, proof = classify(row, label_ids, protocols, removed.get(row["raw_id"], set()))
        license_status, license_evidence = license_for(row, licenses, proxy_license)
        exact = exact_official.get(text_hash, set())
        near = set(nearby(shingles(clean, 5), official_grams, answer_index, 8, .35, .50)) - exact
        flags = sorted(k for k, v in row.items() if k.startswith("flag_") and v is True)
        leaked = row.get("flag_near_train_prompt") or row.get("flag_train_prompt_regen")
        if source != "benchmarks-proxy":
            leaked = leaked or "train_prompt_overlap" in removed.get(row["raw_id"], set())
        risk_source = TRAIN_INFORMED.get(row["source_dataset"], "")
        if source == "benchmarks-proxy" and row.get("bank") == "pv":
            risk_source = "prompt_bank_contains_reconstructed_official_prompts"
        if row["prompt_norm"]:
            prompt_sources[row["prompt_norm"]].add(source)
            prompt_labels[source, row["prompt_norm"]].add(label)
            prompt_counts[source, row["prompt_norm"]] += 1
        for name, condition in {
            "official_exact_all": exact, "official_exact_train_fold": exact - validation_ids,
            "official_exact_validation": exact & validation_ids,
            "official_near_all": near, "official_near_train_fold": near - validation_ids,
            "official_near_validation": near & validation_ids, "upstream_leakage_flag": leaked,
            "source_level_contamination_risk": risk_source, "external_prompt_text_available": row["prompt_norm"],
            "external_prompt_text_missing": not row["prompt_norm"],
            **{name: True for name in flags},
        }.items():
            overlap[source, name] += bool(condition)
        record = {
            "text": row["text"], "model": label, "label_id": label_ids.get(label),
            "source": source, "source_dataset": row["source_dataset"], "source_file": row["source_file"],
            "source_row": row["source_row"], "raw_id": row["raw_id"], "audit_id": row["audit_id"],
            "served_model": row.get("gen_served_model") or None, "route": row.get("gen_route") or None,
            "requested_model_slug": row.get("model_slug") or None,
            "also_in": row.get("also_in") or "", "prompt_id": row["prompt_id"],
            "prompt_text_sha256": digest(row["prompt_norm"]) if row["prompt_norm"] else "",
            "prompt_evidence": row.get("prompt_evidence") or ("request" if row["prompt_norm"] else ""),
            "text_length": len(row["text"] or ""), "quality_tier": tier, "quality_evidence": proof,
            "license_status": license_status, "license_evidence": license_evidence,
            "protocol_evidence": protocols.get(row["source_dataset"], {}).get("evidence", ""),
            "official_prompt_status": "flagged_by_upstream" if leaked else "unverified_official_prompt_text_unavailable",
            "text_sha256": text_hash, "official_exact_ids": "|".join(sorted(exact)),
            "official_near_ids": "|".join(sorted(near)), "upstream_flags": "|".join(flags),
            "source_contamination_risk": risk_source,
        }
        rows.append(record)
        if text_hash:
            hashes[text_hash].append(record)

    print(f"Audited {len(rows):,} rows; analyzing duplicates and prompts.", flush=True)
    reasons = {}
    pool = []
    assert len({r["audit_id"] for r in rows}) == len(rows), "Duplicate raw record identity"
    for group in hashes.values():
        counts = Counter(r["source"] for r in group)
        for source, count in counts.items():
            overlap[source, "internal_exact_groups"] += count > 1
            overlap[source, "internal_exact_excess"] += count - 1
        for i, left in enumerate(sorted(counts)):
            for right in sorted(counts)[i + 1:]:
                overlap[f"{left}|{right}", "external_shared_exact_texts"] += 1
        same_label = len({r["model"] for r in group}) == 1
        blocked_group = any(r["official_exact_ids"] or r["official_near_ids"]
                            or r["official_prompt_status"] == "flagged_by_upstream"
                            or r["source_contamination_risk"] for r in group)
        kept = []
        for r in group:
            row_reasons = []
            if r["quality_tier"] != "A":
                row_reasons.append(r["quality_evidence"])
            if r["license_status"] != "allowed":
                row_reasons.append("license_" + r["license_status"])
            if not same_label:
                row_reasons.append("duplicate_text_conflicting_labels")
            if blocked_group:
                row_reasons.append("text_or_source_contamination_evidence")
            reasons[r["audit_id"]] = row_reasons
            if not row_reasons:
                kept.append(r)
        if kept:
            winner = min(kept, key=lambda r: (r["quality_evidence"] != "checked_provider_route_and_exact_returned_id",
                                             r["source"] != "open-pool", r["source_dataset"], r["source_row"]))
            winner["duplicate_audit_ids"] = "|".join(r["audit_id"] for r in group if r is not winner)
            pool.append(winner)
            for row in kept:
                if row is not winner:
                    reasons[row["audit_id"]].append("duplicate_of:" + winner["audit_id"])

    for (source, prompt), count in prompt_counts.items():
        overlap[source, "internal_exact_prompt_groups"] += count > 1
        overlap[source, "internal_exact_prompt_cross_label_groups"] += len(prompt_labels[source, prompt]) > 1
    for sources in prompt_sources.values():
        for i, left in enumerate(sorted(sources)):
            for right in sorted(sources)[i + 1:]:
                overlap[f"{left}|{right}", "external_shared_exact_prompts"] += 1
    # Compare distinct available external prompts, including within-source paraphrases.
    prompt_grams = {text: shingles(text, 3) for text in prompt_sources}
    prompt_index = make_index(prompt_grams, 60)
    near_prompt_pairs = []
    for left, grams in prompt_grams.items():
        for right in sorted(nearby(grams, prompt_grams, prompt_index, 3, .80)):
            if left >= right:
                continue
            scope = "|".join(sorted(prompt_sources[left] | prompt_sources[right]))
            overlap[scope, "external_near_prompt_pairs"] += 1
            near_prompt_pairs.append({"left_sha256": digest(left), "right_sha256": digest(right),
                                      "source_scope": scope,
                                      "jaccard": round(len(grams & prompt_grams[right]) / len(grams | prompt_grams[right]), 6)})
    write_csv("q3_near_prompt_pairs.csv", near_prompt_pairs,
              ["left_sha256", "right_sha256", "source_scope", "jaccard"])
    for source in inputs:
        for metric in ("internal_exact_groups", "internal_exact_excess", "external_shared_exact_prompts",
                       "external_near_prompt_pairs"):
            overlap[source, metric] += 0

    selected = select(pool, labels)
    selected_ids = {r["audit_id"] for r in selected}
    for r in pool:
        if r["audit_id"] not in selected_ids:
            reasons[r["audit_id"]].append("not_sampled_within_balanced_quota")
    roster = [r for r in rows if r["audit_id"] not in selected_ids]
    exclusion_fields = ["audit_id", "raw_id", "source", "source_dataset", "source_file", "source_row",
                        "model", "label_id", "served_model", "requested_model_slug", "quality_tier",
                        "quality_evidence", "license_status", "license_evidence", "text_sha256", "prompt_id",
                        "prompt_text_sha256", "official_prompt_status", "official_exact_ids", "official_near_ids",
                        "upstream_flags", "source_contamination_risk"]
    write_csv("exclusion_report.csv",
              ({**{k: r[k] for k in exclusion_fields},
                "reasons": "|".join(reasons.get(r["audit_id"], [r["quality_evidence"]]))} for r in roster),
              exclusion_fields + ["reasons"])

    quality = defaultdict(list)
    source_counts = Counter()
    for r in rows:
        quality[r["model"], r["quality_tier"], r["license_status"]].append(r["text_length"])
        source_counts[r["source"], r["source_dataset"], r["model"], r["quality_tier"], r["license_status"]] += 1
    quality_rows = [dict(model=k[0], quality_tier=k[1], license_status=k[2], count=len(v), **lengths(v))
                    for k, v in sorted(quality.items())]
    write_csv("data_quality_tiers.csv", quality_rows, list(quality_rows[0]))
    source_fields = ["source", "source_dataset", "model", "quality_tier", "license_status"]
    final_sources = Counter((r["source"], r["source_dataset"], r["model"], "A", "allowed") for r in selected)
    pool_sources = Counter((r["source"], r["source_dataset"], r["model"], "A", "allowed") for r in pool)
    write_csv("source_distribution.csv",
              ({**dict(zip(source_fields, key)), "rows": count, "eligible": pool_sources[key],
                "selected": final_sources[key]} for key, count in sorted(source_counts.items())),
              source_fields + ["rows", "eligible", "selected"])
    by_label = Counter((r["model"], r["quality_tier"]) for r in rows)
    eligible = Counter(r["model"] for r in pool)
    labeled_a = Counter(r["model"] for r in rows if r["quality_tier"] == "A" and r["license_status"] == "allowed")
    high = [{"model": label, "label_id": label_ids[label], **{tier: by_label[label, tier] for tier in "ABC"},
             "a_license_allowed": labeled_a[label], "eligible_unique": eligible[label]} for label in labels]
    write_csv("high_confidence_distribution.csv", high, list(high[0]))
    final_rows = []
    for label in labels:
        subset = [r for r in selected if r["model"] == label]
        by_source = Counter(r["source_dataset"] for r in subset)
        final_rows.append({"model": label, "label_id": label_ids[label], "eligible": eligible[label],
                           "selected": len(subset), "upstream_sources": len(by_source),
                           "largest_upstream_source_count": max(by_source.values(), default=0),
                           **lengths([r["text_length"] for r in subset])})
    write_csv("final_class_distribution.csv", final_rows, list(final_rows[0]))
    write_csv("overlap_report.csv",
              (dict(scope=scope, check=check, count=count) for (scope, check), count in sorted(overlap.items())),
              ["scope", "check", "count"])

    assert len({r["text_sha256"] for r in selected}) == len(selected)
    assert all(r["quality_tier"] == "A" and r["license_status"] == "allowed"
               and not r["official_exact_ids"] and not r["official_near_ids"]
               and not r["source_contamination_risk"]
               and r["official_prompt_status"] != "flagged_by_upstream" for r in selected)
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    # Keep a typed and usable dataset even if a stricter evidence review finds no candidates.
    schema_fields = [(key, pa.int64() if key in {"source_row", "label_id", "text_length"} else pa.string())
                     for key in rows[0]]
    if "duplicate_audit_ids" not in rows[0]:
        schema_fields.append(("duplicate_audit_ids", pa.string()))
    table = pa.Table.from_pylist(selected, schema=pa.schema(schema_fields))
    temp = FINAL.with_suffix(".tmp")
    pq.write_table(table, temp, compression="zstd")
    temp.replace(FINAL)
    assert pq.ParquetFile(FINAL).metadata.num_rows == len(selected)
    evidence = [official_path, split_path, *inputs.values(), protocol_path, license_path, removed_path,
                prompt_path, proxy_meta, PROXY / "README.md", OPEN / "dataset-metadata.json",
                Path(__file__), Path(__file__).with_name("q3_rules.py")]
    license_counts = Counter(r["license_status"] for r in rows)
    manifest = {
        "seed": SEED, "target": TARGET, "source_rows": dict(Counter(r["source"] for r in rows)),
        "quality_tiers": dict(Counter(r["quality_tier"] for r in rows)),
        "license_status": {status: license_counts[status] for status in ("allowed", "restricted", "unknown")},
        "eligible_unique": len(pool), "selected": len(selected), "excluded": len(roster),
        "labels": label_ids, "class_distribution": final_rows,
        "official_prompt_status": "unverified: official train.csv has prompt IDs only",
        "upstream_selection_risk": "Open Pool publisher used official-data-informed selection; not independently removable across the aggregate.",
        "near_answer_method": {"word_shingle": 5, "min_rare_shared": 8, "jaccard": .35, "containment": .50},
        "near_external_prompt_method": {"word_shingle": 3, "min_rare_shared": 3, "jaccard": .80},
        "runtime": {"pyarrow": pa.__version__, "numpy": np.__version__},
        "inputs": {path.relative_to(ROOT).as_posix(): sha_file(path) for path in evidence},
        "output": {"path": FINAL.relative_to(ROOT).as_posix(), "sha256": sha_file(FINAL),
                   "bytes": FINAL.stat().st_size, "schema": str(table.schema)},
    }
    (REPORT / "q3_data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    print({key: manifest[key] for key in ("source_rows", "quality_tiers", "eligible_unique", "selected", "excluded")})


if __name__ == "__main__":
    main()
