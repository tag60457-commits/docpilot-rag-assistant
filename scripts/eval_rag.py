"""Very small RAG eval helper.

Usage:
  python scripts/eval_rag.py --base http://127.0.0.1:8000 --q "..."

This is intentionally minimal; extend with a question set (JSONL) later.
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--q", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    res = post_json(f"{args.base}/ask?k={args.k}", {"question": args.q})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
