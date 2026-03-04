import yaml
from pathlib import Path

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main(cfg_path: str):
    cfg = load_config(cfg_path)

    # global params
    chunk_size = int(cfg["chunk_size"])
    overlap = int(cfg["overlap"])
    mode = cfg.get("mode", "within_page")
    min_chunk_chars = int(cfg.get("min_chunk_chars", 1))
    strip_whitespace = bool(cfg.get("strip_whitespace", True))

    jobs = cfg.get("jobs", [])
    if not jobs:
        raise ValueError("No jobs found in config under key: jobs")

    for job in jobs:
        run_one_job(
            job=job,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
            min_chunk_chars=min_chunk_chars,
            strip_whitespace=strip_whitespace,
        )

def run_one_job(*, job: dict, chunk_size: int, overlap: int, mode: str, min_chunk_chars: int, strip_whitespace: bool):
    # TODO: implement pages -> chunks
    raise NotImplementedError

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)