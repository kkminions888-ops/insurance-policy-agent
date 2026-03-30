import os
import json
from pathlib import Path
import argparse
import yaml
import re

def clean_page_text(text: str) -> str:
    # 统一空白
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)

    # 按行压缩：去掉空行；连续重复行只保留一行
    lines = [ln.strip() for ln in t.split("\n")]
    out = []
    prev = None
    for ln in lines:
        if not ln:
            continue
        if ln == prev:
            continue
        out.append(ln)
        prev = ln

    return "\n".join(out).strip()
def sliding_window_chunk(text: str, chunk_size: int, overlap: int, min_chunk_chars: int = 1):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    t = text or ""
    n = len(t)
    if n == 0:
        return []

    step = chunk_size - overlap
    out = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunk_text = t[start:end]
        if len(chunk_text.strip()) >= min_chunk_chars:
            out.append((chunk_text, start, end))
        if end == n:
            break
        start += step
    return out

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def make_chunk_id(doc_id: str, page_number: int, chunk_idx: int) -> str:
    return f"{doc_id}_p{page_number:04d}_c{chunk_idx:03d}"

def run_one_job(job: dict, chunk_size: int, overlap: int, mode: str, min_chunk_chars: int, strip_whitespace: bool):
    if mode != "within_page":
        raise ValueError(f"baseline only supports mode=within_page, got: {mode}")

    in_path = job["input_pages_jsonl"]
    out_path = job["output_chunks_jsonl"]
    fallback_doc_id = job.get("doc_id")

    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

    n_pages = 0
    n_chunks = 0

    with open(in_path, "r", encoding="utf-8") as fi, open(out_path, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            page = json.loads(line)

            # 如果字段名不同，只改这里三行
            doc_id = page.get("doc_id") or fallback_doc_id
            page_number = int(page["page"])
            text = page.get("text", "")

            if doc_id is None:
                raise ValueError("Missing doc_id in page record and in job config")

            if strip_whitespace:
                text = text.strip()

            text = clean_page_text(text)

            n_pages += 1

            chunks = sliding_window_chunk(text, chunk_size, overlap, min_chunk_chars=min_chunk_chars)
            for i, (ctext, s, e) in enumerate(chunks, start=1):
                rec = {
                    "chunk_id": make_chunk_id(doc_id, page_number, i),
                    "doc_id": doc_id,
                    "page_start": page_number,
                    "page_end": page_number,
                    "char_start": s,
                    "char_end": e,
                    "text": ctext,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                }
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunks += 1

    print(f"[chunk_pages] doc={fallback_doc_id} pages={n_pages} chunks={n_chunks} -> {out_path}")

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    chunk_size = int(cfg["chunk_size"])
    overlap = int(cfg["overlap"])
    mode = cfg.get("mode", "within_page")
    min_chunk_chars = int(cfg.get("min_chunk_chars", 1))
    strip_whitespace = bool(cfg.get("strip_whitespace", True))

    jobs = cfg.get("jobs", [])
    if not jobs:
        raise ValueError("No jobs found in config under key: jobs")

    for job in jobs:
        run_one_job(job, chunk_size, overlap, mode, min_chunk_chars, strip_whitespace)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)