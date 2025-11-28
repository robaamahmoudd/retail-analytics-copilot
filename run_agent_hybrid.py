import argparse
import json
import os
from typing import Any, Dict

from agent.graph_hybrid import HybridAgent


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Hybrid Retail Analytics Copilot")
    parser.add_argument(
        "--batch",
        type=str,
        required=True,
        help="Path to input JSONL with questions (sample_questions_hybrid_eval.jsonl)",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Path to output JSONL file (outputs_hybrid.jsonl)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=os.path.join("data", "northwind.sqlite"),
        help="Path to northwind sqlite database",
    )
    parser.add_argument(
        "--docs",
        type=str,
        default="docs",
        help="Path to docs directory (for RAG)",
    )

    args = parser.parse_args()

    agent = HybridAgent(db_path=args.db, docs_path=args.docs)

    outputs = []
    for item in load_jsonl(args.batch):
        qid = item.get("id")
        question = item.get("question")
        format_hint = item.get("format_hint", "")

        result: Dict[str, Any] = agent.run(question)

        # Make sure explanation <= 2 sentences (simple truncation)
        explanation = result.get("explanation") or ""
        if explanation.count(".") > 1:
            # keep up to second period
            parts = explanation.split(".")
            explanation = ".".join(parts[:2]).strip()
            if explanation and not explanation.endswith("."):
                explanation += "."

        outputs.append(
            {
                "id": qid,
                "final_answer": result.get("final_answer"),
                "sql": result.get("sql"),
                "confidence": float(result.get("confidence") or 0.0),
                "explanation": explanation,
                "citations": result.get("citations") or [],
            }
        )

    write_jsonl(args.out, outputs)
    print(f"Wrote {len(outputs)} results to {args.out}")


if __name__ == "__main__":
    main()
