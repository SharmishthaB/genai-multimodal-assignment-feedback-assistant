"""
Re-verification script for KnowledgeRepository retrieval evaluation.
Runs the 10-query Hit-Rate@3 evaluation from notebooks/dev-a-rag-rubric.ipynb (Cell 26)
using the fixed bge-small-en-v1.5 query embeddings in src/repository.py.
"""

import json
import logging
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CHROMA_PATH, RUBRIC_PATH
from src.repository import KnowledgeRepository, build_vector_database


def load_test_queries():
    nb_path = ROOT / "notebooks" / "dev-a-rag-rubric.ipynb"
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    cell26_src = nb["cells"][26]["source"]
    if isinstance(cell26_src, list):
        cell26_src = "".join(cell26_src)
    ns = {"logger": logging.getLogger("eval_fixed")}
    exec(cell26_src, ns)
    return ns["TEST_QUERIES"]


def run_eval(chroma_path: str, rubric_path: str, k: int = 3) -> float:
    test_queries = load_test_queries()
    repo = KnowledgeRepository(chroma_path=chroma_path, rubric_path=rubric_path)

    hits = 0
    for i, q in enumerate(test_queries, 1):
        res = repo.retrieve_rubric(q["topic"], q["error_description"], k=k)
        ids = [r["rule_id"] for r in res]
        is_hit = any(e in ids for e in q["expected_rule_ids"])
        if is_hit:
            hits += 1
        mark = "HIT " if is_hit else "MISS"
        print(f"[{i:2d}] {mark} | {q['topic']:28s} | expected={q['expected_rule_ids']} | top{k}={ids}")

    hit_rate = hits / len(test_queries)
    print(f"Hit Rate @ {k}: {hits}/{len(test_queries)} = {hit_rate:.1%}")
    return hit_rate


if __name__ == "__main__":
    rubric_path = RUBRIC_PATH if os.path.exists(RUBRIC_PATH) else str(ROOT / "ml_rubric.md")
    if os.path.exists(os.path.join(CHROMA_PATH, "chroma.sqlite3")):
        run_eval(CHROMA_PATH, rubric_path)
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            build_vector_database(chroma_path=tmpdir, rubric_path=rubric_path, pdf_dir=None)
            run_eval(tmpdir, rubric_path)
