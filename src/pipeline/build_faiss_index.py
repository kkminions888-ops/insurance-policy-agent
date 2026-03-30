import os, json, argparse
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main(chunks_path: str, out_dir: str, model_name: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) load chunks
    metas = []
    texts = []
    for rec in iter_jsonl(chunks_path):
        metas.append({
            "chunk_id": rec["chunk_id"],
            "doc_id": rec["doc_id"],
            "page_start": rec["page_start"],
            "page_end": rec["page_end"],
            "text": rec["text"],
        })
        texts.append(rec["text"])

    if not texts:
        raise ValueError(f"No chunks loaded from: {chunks_path}")

    # 2) embed
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    embs = np.asarray(embs, dtype="float32")
    dim = embs.shape[1]

    # 3) build faiss index (cosine via inner product with normalized vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # 4) save
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "chunk_meta.jsonl"), "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    cfg = {"chunks_path": chunks_path, "model_name": model_name, "dim": dim, "count": len(metas)}
    with open(os.path.join(out_dir, "index_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[build_faiss_index] chunks={len(metas)} dim={dim} -> {out_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()
    main(args.chunks, args.out_dir, args.model)