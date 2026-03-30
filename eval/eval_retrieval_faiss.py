import os
import json
import argparse
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def hit_and_mrr_at_k(retrieved_pages: List[int], gold_pages: List[int], k: int) -> Tuple[int, float]:
    """
    Hit@K: topK 是否命中任一 gold_page
    MRR@K: 第一次命中的 rank 的倒数 (1/rank)，若没命中则 0
    """
    gold = set(int(x) for x in gold_pages)
    topk = retrieved_pages[:k]

    hit = 1 if any(p in gold for p in topk) else 0

    rr = 0.0
    for idx, p in enumerate(topk, start=1):
        if p in gold:
            rr = 1.0 / idx
            break

    return hit, rr


def main(
    questions_path: str,
    index_dir: str,
    out_dir: str,
    model_name: str,
    topk: int,
    k_eval: int,
):
    idx_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "chunk_meta.jsonl")

    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"Missing FAISS index: {idx_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing meta file: {meta_path}")

    questions = load_jsonl(questions_path)
    if not questions:
        raise ValueError(f"No questions loaded from: {questions_path}")

    metas = load_jsonl(meta_path)
    if not metas:
        raise ValueError(f"No metas loaded from: {meta_path}")

    index = faiss.read_index(idx_path)
    model = SentenceTransformer(model_name)

    # 逐题评测
    per_q_results = []
    hits = []
    mrrs = []

    for q in questions:
        qid = q.get("id")
        query = q.get("question")
        gold_pages = q.get("gold_pages", [])

        if not qid or not query:
            raise ValueError(f"Invalid question record (missing id/question): {q}")

        # embed + search
        q_emb = model.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, ids = index.search(q_emb, topk)

        ids = ids[0].tolist()
        scores = scores[0].tolist()

        retrieved = []
        retrieved_pages = []
        for rank, (i, s) in enumerate(zip(ids, scores), start=1):
            m = metas[i]
            rec = {
                "rank": rank,
                "score": float(s),
                "chunk_id": m["chunk_id"],
                "doc_id": m["doc_id"],
                "page_start": int(m["page_start"]),
                "page_end": int(m.get("page_end", m["page_start"])),
                "text_preview": m["text"][:200].replace("\n", " "),
            }
            retrieved.append(rec)
            retrieved_pages.append(rec["page_start"])

        hit, rr = hit_and_mrr_at_k(retrieved_pages, gold_pages, k_eval)
        hits.append(hit)
        mrrs.append(rr)

        per_q_results.append(
            {
                "id": qid,
                "question": query,
                "gold_pages": gold_pages,
                "topk": retrieved,
                "hit": hit,
                "rr": rr,
            }
        )

    n = len(per_q_results)
    hit_rate = sum(hits) / n
    mrr = sum(mrrs) / n

    os.makedirs(out_dir, exist_ok=True)

    # 输出：逐题检索结果
    results_path = os.path.join(out_dir, "retrieval_results.jsonl")
    save_jsonl(results_path, per_q_results)

    # 输出：summary report
    summary = {
        "questions_path": questions_path,
        "index_dir": index_dir,
        "model_name": model_name,
        "topk_retrieved": topk,
        "k_eval": k_eval,
        "n_questions": n,
        "Hit@K": hit_rate,
        "MRR@K": mrr,
        "results_path": results_path,
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[eval] n={n} Hit@{k_eval}={hit_rate:.3f} MRR@{k_eval}={mrr:.3f}")
    print(f"[eval] wrote: {results_path}")
    print(f"[eval] wrote: {os.path.join(out_dir, 'report.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="Path to questions jsonl with gold_pages")
    ap.add_argument("--index_dir", required=True, help="Directory containing faiss.index and chunk_meta.jsonl")
    ap.add_argument("--out_dir", required=True, help="Output directory for eval results")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--topk", type=int, default=10, help="How many chunks to retrieve")
    ap.add_argument("--k_eval", type=int, default=3, help="K for Hit@K and MRR@K")
    args = ap.parse_args()

    main(
        questions_path=args.questions,
        index_dir=args.index_dir,
        out_dir=args.out_dir,
        model_name=args.model,
        topk=args.topk,
        k_eval=args.k_eval,
    )