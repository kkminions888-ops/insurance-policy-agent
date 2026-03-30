# src/pipeline/validate_answer.py
# Validate that an LLM answer complies with strict citation rules.

import json
import re
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple


CITE_PATTERN = re.compile(r"\[[^\[\]]+\]")  # matches [ ... ]


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_bullet_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("-") or s.startswith("•") or s[:2].isdigit() and s[1] in [")", "."]


def extract_citations(text: str) -> List[str]:
    # returns keys WITHOUT surrounding brackets
    raw = CITE_PATTERN.findall(text or "")
    return [r[1:-1].strip() for r in raw]


def validate(answer_obj: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    answer_text = answer_obj.get("answer", "")
    used = answer_obj.get("used_citations", []) or []
    provided = answer_obj.get("provided_citation_keys", []) or []

    used_set = set(used)
    provided_set = set(provided)

    errors = []

    # 1) used_citations must be subset of provided
    extra_used = sorted(list(used_set - provided_set))
    if extra_used:
        errors.append(f"used_citations contains keys not in provided_citation_keys: {extra_used[:20]}")

    # 2) every bullet line must contain at least one citation
    bullet_lines = [ln for ln in (answer_text.splitlines() if isinstance(answer_text, str) else []) if is_bullet_line(ln)]
    bullet_missing = []
    for ln in bullet_lines:
        if not extract_citations(ln):
            bullet_missing.append(ln.strip())

    if bullet_missing:
        errors.append(f"{len(bullet_missing)} bullet lines missing citations (showing up to 10): {bullet_missing[:10]}")

    # 3) any citation appearing in text must be in provided (strict)
    in_text = set(extract_citations(answer_text))
    extra_in_text = sorted(list(in_text - provided_set))
    if extra_in_text:
        errors.append(f"answer text contains citations not in provided_citation_keys: {extra_in_text[:20]}")

    ok = len(errors) == 0
    report = {
        "ok": ok,
        "num_bullet_lines": len(bullet_lines),
        "num_citations_in_text": len(in_text),
        "errors": errors,
    }
    return ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer_path", required=True, help="Path to answer_*.json output from answer_llm.py")
    ap.add_argument("--fail_exit_code", type=int, default=2, help="Exit code on validation failure")
    args = ap.parse_args()

    obj = load_json(args.answer_path)
    ok, report = validate(obj)

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not ok:
        raise SystemExit(args.fail_exit_code)


if __name__ == "__main__":
    main()