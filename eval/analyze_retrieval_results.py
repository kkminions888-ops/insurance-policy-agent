import json

PATH = "reports/eval/bupa_gold_blind10_baseline_800_150/retrieval_results.jsonl"

with open(PATH, "r", encoding="utf-8") as f:
    rows = [json.loads(l) for l in f if l.strip()]

fails = [r for r in rows if r["hit"] == 0]
print("n_total =", len(rows))
print("n_fail  =", len(fails))

for r in fails:
    print("\n===", r["id"], "===")
    print("Q:", r["question"])
    print("gold_pages:", r["gold_pages"])
    for t in r["topk"][:3]:
        print(f"- rank={t['rank']} score={t['score']:.4f} p{t['page_start']} {t['chunk_id']} | {t['text_preview']}")