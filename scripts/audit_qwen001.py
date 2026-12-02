"""QWEN-001 Q0 read-only audit. No training or dataset merging."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/QWEN-001"
RAW=ROOT/"data/external/raw"
def dump(name,rows,columns):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,columns);w.writeheader();w.writerows(rows)
def load(path):
    if path.suffix==".parquet":return pq.read_table(path)
    return pc.read_csv(path,parse_options=pc.ParseOptions(newlines_in_values=True))
def digest(text):
    normalized=re.sub(r"\s+"," ",unicodedata.normalize("NFKC",text)).strip()
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else None
official=load(ROOT/"data/raw/train.csv").to_pylist()
labels=sorted({r["model"] for r in official})
train_hash={digest(r["text"]) for r in official}
groups=set(json.loads((ROOT/"experiments/EXP-001/local-kaggle-parity-metrics.json").read_text())["validation_groups"])
valid_hash={digest(r["text"]) for r in official if r["prompt_id"] in groups}
inventory=[];schemas={};sources=[];distributions=[];overlap=[];corpora={};stats={}
for folder in sorted(RAW.iterdir()):
    for path in sorted(folder.rglob("*")):
        if not path.is_file():continue
        entry=dict(dataset=folder.name,file=str(path.relative_to(folder)),bytes=path.stat().st_size,
                   sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest(),
                   local_completed_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
                   audited_utc=datetime.now(timezone.utc).isoformat(),rows="")
        if path.suffix in (".csv",".parquet"):
            t=load(path);entry["rows"]=t.num_rows
            schemas[f"{folder.name}/{path.name}"]={"rows":t.num_rows,"schema":str(t.schema),
                 "nulls":{c:t[c].null_count for c in t.column_names}}
        inventory.append(entry)
    main=folder/("ntl_open_pool.parquet" if folder.name=="open-pool" else "ntl_proxy_generations.csv")
    if not main.exists():continue
    rows=load(main).to_pylist();corpora[folder.name]=rows
    hashes=Counter(digest(r["text"]) for r in rows if digest(r["text"]))
    counts=Counter(r["model"] for r in rows)
    for label,count in counts.items():
        distributions.append(dict(dataset=folder.name,label=label,count=count,mapping="exact" if label in labels else "unmapped"))
    for field in rows[0]:
        if any(s in field.lower() for s in ("source","provider","served","route","model","license","bank","finish","flag","reasoning")):
            for value,count in Counter(str(r.get(field)) for r in rows).items():
                sources.append(dict(dataset=folder.name,field=field,value=value,count=count))
    lengths=np.array([len(r["text"] or "") for r in rows])
    stat={"rows":len(rows),"labels":dict(counts),"missing_labels":sorted(set(labels)-set(counts)),
          "empty_text":sum(not (r["text"] or "").strip() for r in rows),
          "text_chars_quantiles":dict(zip(["min","p25","median","p75","p95","max"],np.quantile(lengths,[0,.25,.5,.75,.95,1]).tolist())),
          "unique_texts":len(hashes),"duplicate_excess":sum(hashes.values())-len(hashes),
          "fields":list(rows[0]),"numeric_audit":{}}
    for key in rows[0]:
        if any(s in key.lower() for s in ("sim","cos","leak","flag")):
            values=[r[key] for r in rows if isinstance(r[key],(int,float)) and not isinstance(r[key],bool)]
            if values:stat["numeric_audit"][key]={"min":min(values),"max":max(values),"mean":float(np.mean(values))}
    stats[folder.name]=stat
    for other,hs in (("self",set(hashes)),("official_train",train_hash),("EXP001_fixed_validation",valid_hash)):
        shared=set(hashes)&hs
        overlap.append(dict(left=folder.name,right=other,shared_unique_texts=len(shared) if other!="self" else sum(v>1 for v in hashes.values()),
                            affected_rows=sum(hashes[h] for h in shared) if other!="self" else sum(v for v in hashes.values() if v>1),
                            duplicate_excess=stat["duplicate_excess"] if other=="self" else ""))
if len(corpora)==2:
    a,b=corpora
    ha={digest(r["text"]) for r in corpora[a]};hb={digest(r["text"]) for r in corpora[b]}
    overlap.append(dict(left=a,right=b,shared_unique_texts=len(ha&hb),affected_rows=sum(digest(r["text"]) in ha for r in corpora[b]),duplicate_excess=""))
coverage=[]
for label in labels:
    row={"model":label};all_hash=set();raw=0
    for name in ("open-pool","openrouter-openai","benchmarks-proxy"):
        selected=[r for r in corpora.get(name,[]) if r["model"]==label]
        row[name]=len(selected) if name in corpora else "UNAVAILABLE"
        raw+=len(selected);all_hash.update(digest(r["text"]) for r in selected if digest(r["text"]))
    row.update(raw_total_available=raw,deduplicated_available=len(all_hash));coverage.append(row)
dump("dataset_inventory.csv",inventory,list(inventory[0]))
dump("label_distribution.csv",distributions,["dataset","label","count","mapping"])
dump("source_distribution.csv",sources,["dataset","field","value","count"])
dump("overlap_report.csv",overlap,list(overlap[0]))
dump("class_coverage.csv",coverage,list(coverage[0]))
(OUT/"audit_details.json").write_text(json.dumps({"datasets":stats,"schemas":schemas,"validation_rows":sum(r["prompt_id"] in groups for r in official)},ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(stats,ensure_ascii=False,indent=2))
print(overlap)
print(coverage)
