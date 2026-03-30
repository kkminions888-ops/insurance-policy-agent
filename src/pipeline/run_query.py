# src/pipeline/run_query.py
# Orchestrator: router -> answer_rag -> answer_llm (qwen) -> validate
# Uses subprocess to avoid tight coupling between scripts.
#
# Usage example (PowerShell):
#   Set-Content -Path .\data\processed\q.txt -Value 'What are the excess and co-payment details?' -Encoding utf8
#   python src/pipeline/run_query.py --query_file data/processed/q.txt --router_config configs/router/bupa_router_v1.yaml --out_dir reports/runs --run_name fee_v1

import os
import re
import json
import time
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Any, List

try:
    import yaml  # pip install pyyaml
except Exception:
    yaml = None


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def write_text(path: str, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def load_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("Missing dependency: pyyaml. Install with: pip install pyyaml")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def choose_route(router_cfg: Dict[str, Any], query: str) -> Dict[str, Any]:
    q = norm(query)
    routes = router_cfg.get("routes", {}) or {}
    best = None
    best_hits = 0

    for name, r in routes.items():
        kws = r.get("keywords", []) or []
        hits = 0
        for kw in kws:
            if norm(kw) in q:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best = {"name": name, "cfg": r}

    if best is None:
        d = router_cfg.get("default", {}) or {}
        return {"name": "default", "cfg": d}

    return best


def resolve_index_dirs(index_set: str, gold_index: str, retail_index: str) -> List[str]:
    index_set = (index_set or "both").lower()
    if index_set == "gold":
        return [gold_index]
    if index_set == "retail":
        return [retail_index]
    return [gold_index, retail_index]


def maybe_anchor_from_query(query: str) -> str:
    """
    Minimal heuristic:
    - If query contains a quoted phrase "..." use that phrase as anchor.
    - Else return empty (no anchor).
    """
    m = re.search(r"\"([^\"]{3,})\"", query)
    if m:
        return m.group(1).strip()
    return ""


def run(cmd: List[str]) -> None:
    # print command for debug
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--query_file", required=True, help="UTF-8 text file containing the query")
    ap.add_argument("--router_config", required=True, help="YAML router config path")
    ap.add_argument("--out_dir", required=True, help="Output directory for this run (reports)")
    ap.add_argument("--run_name", default=None, help="Optional run name (default: timestamp)")

    ap.add_argument("--gold_index", default="data/processed/index/bupa_gold_brochure_v1")
    ap.add_argument("--retail_index", default="data/processed/index/bupa_retail_info_guide_v1")

    # retrieval knobs
    ap.add_argument("--prefilter_k", type=int, default=50)
    ap.add_argument("--topk", type=int, default=5)

    # llm knobs (qwen)
    ap.add_argument("--qwen_model", default="qwen3.5-plus")
    ap.add_argument("--max_evidence_chars", type=int, default=8000)

    args = ap.parse_args()

    query = read_text(args.query_file)
    router_cfg = load_yaml(args.router_config)

    chosen = choose_route(router_cfg, query)
    route_name = chosen["name"]
    route_cfg = chosen["cfg"]

    index_set = route_cfg.get("index_set", router_cfg.get("default", {}).get("index_set", "both"))
    index_dirs = resolve_index_dirs(index_set, args.gold_index, args.retail_index)

    anchor = ""
    if route_cfg.get("anchor", ""):
        anchor = str(route_cfg.get("anchor", "")).strip()
    elif route_cfg.get("anchor_from_query", False):
        anchor = maybe_anchor_from_query(query)

    run_name = args.run_name or now_ts()
    out_root = Path(args.out_dir) / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    # Copy query into run folder for reproducibility
    run_query_file = str(out_root / "query.txt")
    write_text(run_query_file, query)

    retrieval_report = str(out_root / "retrieval.json")
    answer_out = str(out_root / "answer.json")
    validate_out = str(out_root / "validate.json")
    final_report = str(out_root / "run_report.json")

    # 1) Retrieval (answer_rag.py writes report_path)
    rag_cmd = [
        sys.executable if "sys" in globals() else "python",
        "src/pipeline/answer_rag.py",
        "--index_dir",
        *index_dirs,
        "--query_file",
        run_query_file,
        "--prefilter_k",
        str(args.prefilter_k),
        "--topk",
        str(args.topk),
        "--report_path",
        retrieval_report,
    ]
    if anchor:
        rag_cmd += ["--anchor", anchor]

    run(rag_cmd)

    # 2) LLM answer (answer_llm.py)
    llm_cmd = [
        sys.executable if "sys" in globals() else "python",
        "src/pipeline/answer_llm.py",
        "--report_path",
        retrieval_report,
        "--out_path",
        answer_out,
        "--provider",
        "qwen",
        "--model",
        args.qwen_model,
        "--max_evidence_chars",
        str(args.max_evidence_chars),
    ]
    run(llm_cmd)

    # 3) Validate (validate_answer.py)
    # Capture validator output into a file
    try:
        proc = subprocess.run(
            [sys.executable if "sys" in globals() else "python", "src/pipeline/validate_answer.py", "--answer_path", answer_out],
            check=True,
            capture_output=True,
            text=True,
        )
        validate_json = proc.stdout.strip()
        Path(validate_out).write_text(validate_json, encoding="utf-8")
        ok = True
        validate_report = json.loads(validate_json)
    except subprocess.CalledProcessError as e:
        # validator prints JSON to stdout even on failure; try to capture it
        out = (e.stdout or "").strip()
        Path(validate_out).write_text(out or "{}", encoding="utf-8")
        ok = False
        try:
            validate_report = json.loads(out) if out else {"ok": False, "errors": ["validator failed without JSON output"]}
        except Exception:
            validate_report = {"ok": False, "errors": ["validator failed; output not JSON"], "raw": out[:2000]}

    # 4) Final run report
    run_report = {
        "run_name": run_name,
        "query": query,
        "router_config": args.router_config,
        "route": route_name,
        "index_dirs": index_dirs,
        "anchor": anchor,
        "prefilter_k": args.prefilter_k,
        "topk": args.topk,
        "qwen_model": args.qwen_model,
        "max_evidence_chars": args.max_evidence_chars,
        "paths": {
            "query_file": run_query_file,
            "retrieval_report": retrieval_report,
            "answer": answer_out,
            "validate": validate_out,
        },
        "ok": ok,
        "validate": validate_report,
    }

    Path(final_report).write_text(json.dumps(run_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRUN_OK={ok}  report={final_report}")


if __name__ == "__main__":
    import sys
    main()