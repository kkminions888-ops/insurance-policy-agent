import os, json, argparse
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def load_jsonl(path: str):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def main(index_dir: str, query: str, topk: int, model_name: str):
    idx_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "chunk_meta.jsonl")

    index = faiss.read_index(idx_path)
    metas = load_jsonl(meta_path)

    model = SentenceTransformer(model_name)
    q = model.encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")

    scores, ids = index.search(q, topk)
    ids = ids[0].tolist()
    scores = scores[0].tolist()

    for rank, (i, s) in enumerate(zip(ids, scores), start=1):
        m = metas[i]
        print(f"\n#{rank} score={s:.4f}  {m['doc_id']} p{m['page_start']}")
        print(f"chunk_id: {m['chunk_id']}")
        print(m["text"][:400].replace("\n", " "))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dir", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()
    main(args.index_dir, args.query, args.topk, args.model)