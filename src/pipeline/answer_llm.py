# src/pipeline/answer_llm.py
import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

from openai import OpenAI


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str, obj: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def cite_key(c: Dict[str, Any]) -> str:
    # KEY FORMAT (NO BRACKETS): "doc_id pX" or "doc_id pX-pY"
    p = f"p{c['page_start']}" + (f"-{c['page_end']}" if c.get("page_end") != c.get("page_start") else "")
    return f"{c['doc_id']} {p}"


def pack_evidence(rep: Dict[str, Any], max_chars: int = 8000) -> Tuple[str, List[str]]:
    citations = rep.get("citations", [])
    context = rep.get("context", "")
    keys = [cite_key(c) for c in citations]
    packed = context[:max_chars]
    return packed, keys


SYSTEM_PROMPT = """You are an insurance policy analysis assistant.
You MUST answer ONLY using the EVIDENCE provided.
Do NOT invent numbers, rules, or interpretations.
If the evidence does not contain the requested detail, write: Not found in provided documents.
Keep the answer concise and structured.

CITATION RULES (STRICT):
- In the answer text, every bullet point MUST end with one or more citations in BRACKETS, e.g. [bupa_gold_brochure_v1 p13].
- In the JSON field used_citations, return citation KEYS WITHOUT brackets, e.g. "bupa_gold_brochure_v1 p13".
- used_citations MUST be a subset of provided_citation_keys (exact string match).
"""

USER_TEMPLATE = """QUERY:
{query}

PROVIDED_CITATION_KEYS (use these exact keys; used_citations must be a subset):
{provided_keys}

EVIDENCE:
{evidence}

INSTRUCTIONS:
Return JSON with fields:
- answer: string
- used_citations: array of citation keys WITHOUT brackets, subset of PROVIDED_CITATION_KEYS

Answer must be structured with sections:
1) Excess
2) Co-payment

Format:
- Use bullet points under each section.
- Every bullet point MUST end with citations in brackets, e.g. [bupa_gold_brochure_v1 p13].
"""


def make_qwen_client() -> OpenAI:
    """
    DashScope (Qwen) OpenAI-compatible endpoint.
    Env vars:
      - DASHSCOPE_API_KEY
      - DASHSCOPE_BASE_URL (optional)
        * International: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
        * Mainland CN:  https://dashscope.aliyuncs.com/compatible-mode/v1
    """
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing env var: DASHSCOPE_API_KEY")

    base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def run_qwen(model: str, query: str, evidence: str, provided_keys: List[str]) -> Dict[str, Any]:
    client = make_qwen_client()

    msg = USER_TEMPLATE.format(
        query=query,
        evidence=evidence,
        provided_keys="\n".join(f"- {k}" for k in provided_keys),
    )

    resp = client.chat.completions.create(
        model=model,  # e.g. qwen3.5-plus / qwen3.5-flash / qwen-plus / qwen-max
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": msg},
        ],
        temperature=0.0,
    )

    text = resp.choices[0].message.content.strip()

    try:
        return json.loads(text)
    except Exception:
        return {
            "answer": "LLM_OUTPUT_PARSE_ERROR. Model did not return valid JSON.",
            "used_citations": [],
            "raw": text[:3000],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report_path", required=True)
    ap.add_argument("--out_path", required=True)

    ap.add_argument("--provider", default="qwen", choices=["qwen"])
    ap.add_argument("--model", default="qwen3.5-plus")
    ap.add_argument("--max_evidence_chars", type=int, default=8000)

    args = ap.parse_args()

    rep = load_json(args.report_path)
    query = rep["query"]

    evidence, citation_keys = pack_evidence(rep, max_chars=args.max_evidence_chars)

    result = run_qwen(args.model, query, evidence, citation_keys)

    out = {
        "query": query,
        "answer": result.get("answer", ""),
        "used_citations": result.get("used_citations", []),
        "provided_citation_keys": citation_keys,
        "report_path": args.report_path,
        "provider": args.provider,
        "model": args.model,
        "dashscope_base_url": os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    }

    dump_json(args.out_path, out)
    print(f"Wrote: {args.out_path}")


if __name__ == "__main__":
    main()