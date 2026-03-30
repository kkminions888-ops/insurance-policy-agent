# src/pipeline/answer_rag.py
# Minimal, robust RAG retrieval runner (Bupa):
# - Stable query input: --query / --query_file / --query_stdin
# - Multi-index: --index_dir accepts 1+ dirs
# - Two-stage retrieval: prefilter_k (candidate pool per index) -> final topk
# - Evidence anchoring: --anchor filters candidates to those containing phrase (case-insensitive)
# - Evidence quality gating: filter obvious OCR-garbage chunks
# - Clean snippets: dedupe repetitive table/header lines; print 5–10 lines around anchor
# - Optional report dump: --report_path (json)
#
# Notes:
# - Does NOT modify raw/processed data on disk.
# - Designed as a reproducible "answer_rag baseline" stage before any Agent/LLM.

import os
import re
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_query(args) -> str:
    provided = [args.query is not None, args.query_file is not None, args.query_stdin]
    if sum(provided) != 1:
        raise SystemExit("Provide exactly ONE of: --query | --query_file | --query_stdin")

    if args.query is not None:
        return args.query.strip()

    if args.query_file is not None:
        return Path(args.query_file).read_text(encoding="utf-8").strip()

    # stdin
    return sys.stdin.read().strip()


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    q = model.encode([query], normalize_embeddings=True)
    return np.asarray(q, dtype="float32")


def index_search_one(index_dir: str, qvec: np.ndarray, prefilter_k: int) -> Tuple[List[int], List[float], List[Dict[str, Any]]]:
    idx_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "chunk_meta.jsonl")

    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"Missing faiss index: {idx_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing chunk meta: {meta_path}")

    index = faiss.read_index(idx_path)
    metas = load_jsonl(meta_path)

    scores, ids = index.search(qvec, prefilter_k)
    ids = ids[0].tolist()
    scores = scores[0].tolist()
    return ids, scores, metas


def normalize_hit(meta: Dict[str, Any], score: float, index_dir: str, rank_in_index: int) -> Dict[str, Any]:
    # Keep minimal fields for citations; preserve text for evidence snippets.
    page_start = meta.get("page_start", meta.get("page", 0))
    page_end = meta.get("page_end", page_start)

    return {
        "score": float(score),
        "rank_in_index": int(rank_in_index),
        "index_dir": index_dir,
        "chunk_id": meta.get("chunk_id"),
        "doc_id": meta.get("doc_id"),
        "page_start": int(page_start),
        "page_end": int(page_end),
        "text": meta.get("text", ""),
    }


def collect_candidates(index_dirs: List[str], qvec: np.ndarray, prefilter_k: int) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for d in index_dirs:
        ids, scores, metas = index_search_one(d, qvec, prefilter_k)
        for r, (i, s) in enumerate(zip(ids, scores), start=1):
            if i < 0:
                continue
            if i >= len(metas):
                continue
            candidates.append(normalize_hit(metas[i], s, d, r))

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates


def compile_anchor(anchor: str) -> Optional[re.Pattern]:
    if not anchor:
        return None
    return re.compile(re.escape(anchor), re.IGNORECASE)


def filter_by_anchor(candidates: List[Dict[str, Any]], anchor_pat: Optional[re.Pattern]) -> List[Dict[str, Any]]:
    if anchor_pat is None:
        return candidates
    return [h for h in candidates if anchor_pat.search(h.get("text", ""))]


def is_garbage_text(text: str) -> bool:
    """
    Heuristic filter for OCR/garbled chunks.
    Kicks out text like: 'e is r o im ry ...' (many single-letter tokens),
    or very low alnum density.
    """
    if not text:
        return True

    s = text.strip()
    if len(s) < 40:
        return True

    # Ratio of alnum characters (letters/digits) in the whole string
    alnum = sum(ch.isalnum() for ch in s)
    alnum_ratio = alnum / max(1, len(s))
    if alnum_ratio < 0.55:
        return True

    # Many single-letter tokens indicates bad OCR spacing
    tokens = s.split()
    if len(tokens) >= 30:
        single_letter = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
        if single_letter / len(tokens) > 0.25:
            return True

    return False


def dedupe_repetitive_lines(lines: List[str]) -> List[str]:
    """
    Remove obvious table/header repetition without 'cleaning everything'.
    - Compress consecutive identical lines
    - Drop lines that repeat many times (keep first occurrence only)
    """
    # 1) compress consecutive duplicates & drop empty lines
    compressed: List[str] = []
    prev: Optional[str] = None
    for ln in lines:
        ln2 = ln.rstrip()
        if not ln2:
            continue
        if ln2 == prev:
            continue
        compressed.append(ln2)
        prev = ln2

    # 2) drop globally high-frequency lines (keep first occurrence only)
    freq: Dict[str, int] = {}
    for ln in compressed:
        freq[ln] = freq.get(ln, 0) + 1

    out: List[str] = []
    seen: set[str] = set()
    for ln in compressed:
        if freq.get(ln, 0) >= 3:
            if ln in seen:
                continue
            seen.add(ln)
        out.append(ln)

    return out


def snippet_around_anchor(
    text: str,
    anchor_pat: Optional[re.Pattern],
    before_lines: int = 5,
    after_lines: int = 5,
) -> str:
    lines = text.splitlines()
    lines = dedupe_repetitive_lines(lines)

    def head() -> str:
        n = min(len(lines), before_lines + after_lines + 1)
        return "\n".join(lines[:n])

    if anchor_pat is None:
        return head()

    hit_idx: Optional[int] = None
    for i, line in enumerate(lines):
        if anchor_pat.search(line):
            hit_idx = i
            break

    if hit_idx is None:
        return head()

    lo = max(0, hit_idx - before_lines)
    hi = min(len(lines), hit_idx + after_lines + 1)
    return "\n".join(lines[lo:hi])


def build_context(hits: List[Dict[str, Any]], anchor_pat: Optional[re.Pattern]) -> str:
    blocks: List[str] = []
    for h in hits:
        p = f"p{h['page_start']}" + (f"-{h['page_end']}" if h["page_end"] != h["page_start"] else "")
        header = f"[{h['doc_id']} {p} | {h['chunk_id']} | score={h['score']:.3f}]"
        snippet = snippet_around_anchor(h.get("text", ""), anchor_pat, before_lines=5, after_lines=5)
        blocks.append(header + "\n" + snippet)
    return "\n\n".join(blocks)


def dump_report(path: str, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dir", nargs="+", required=True, help="One or more FAISS index directories")
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--query_file", type=str, default=None)
    ap.add_argument("--query_stdin", action="store_true")

    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")

    ap.add_argument("--prefilter_k", type=int, default=50, help="Candidates per index before anchoring")
    ap.add_argument("--topk", type=int, default=3, help="Final TopK outputs after anchoring/filtering")

    ap.add_argument("--anchor", type=str, default="", help="Phrase that must appear in evidence (case-insensitive)")
    ap.add_argument(
        "--no_anchor_fallback",
        action="store_true",
        help="If anchor finds nothing, return empty instead of falling back to vector TopK",
    )

    ap.add_argument(
        "--no_garbage_filter",
        action="store_true",
        help="Disable OCR-garbage filtering (not recommended).",
    )

    ap.add_argument("--report_path", type=str, default=None, help="Optional JSON report output path")

    args = ap.parse_args()
    query = load_query(args)

    model = SentenceTransformer(args.model)
    qvec = encode_query(model, query)

    candidates = collect_candidates(args.index_dir, qvec, args.prefilter_k)
    anchor_pat = compile_anchor(args.anchor)

    # Anchor evidence (optional)
    anchored = filter_by_anchor(candidates, anchor_pat)

    # Garbage filter (recommended)
    if not args.no_garbage_filter:
        anchored = [h for h in anchored if not is_garbage_text(h.get("text", ""))]

    used_anchor = bool(args.anchor)
    if args.anchor and len(anchored) == 0:
        used_anchor = False
        final_hits = [] if args.no_anchor_fallback else candidates[: args.topk]
    else:
        final_hits = (anchored if args.anchor else candidates)[: args.topk]

    citations = [
        {
            "doc_id": h["doc_id"],
            "page_start": h["page_start"],
            "page_end": h["page_end"],
            "chunk_id": h["chunk_id"],
            "score": h["score"],
        }
        for h in final_hits
    ]
    context = build_context(final_hits, anchor_pat)

    print("\n=== QUERY ===")
    print(query)

    print("\n=== ROUTING ===")
    print(f"index_dirs={args.index_dir}")
    print(f"prefilter_k={args.prefilter_k} topk={args.topk} anchor={args.anchor!r} used_anchor={used_anchor}")

    print("\n=== CITATIONS (TopK) ===")
    if not citations:
        print("(none)")
    else:
        for c in citations:
            p = f"p{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
            print(f"- {c['doc_id']} {p} ({c['chunk_id']}) score={c['score']:.3f}")

    print("\n=== CONTEXT (evidence snippets) ===")
    print(context if context else "(empty)")

    if args.report_path:
        dump_report(
            args.report_path,
            {
                "query": query,
                "index_dirs": args.index_dir,
                "model": args.model,
                "prefilter_k": args.prefilter_k,
                "topk": args.topk,
                "anchor": args.anchor,
                "used_anchor": used_anchor,
                "citations": citations,
                "context": context,
            },
        )


if __name__ == "__main__":
    main()