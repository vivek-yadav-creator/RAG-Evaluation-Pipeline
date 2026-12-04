import json
import math
import argparse
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (Faithfulness,AnswerRelevancy,ContextPrecision,)
from ragas.run_config import RunConfig

from backend import (build_index,init_pipeline,run_query,ragas_llm,ragas_embeddings,)

# ---------------- CONFIGURATION ----------------

DATASET_FILE = Path("golden_squad_100.json")
CORPUS_FILE = Path("corpus.txt")
INDEX_DIR = Path("faiss_index_2")

RESULTS = Path("results_2")
RESULTS.mkdir(exist_ok=True)

GEN_FILE = RESULTS / "generation_2.jsonl"
EVAL_FILE = RESULTS / "eval_2.jsonl"

CHUNK_SIZE = 5

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
]

faithfulness = Faithfulness()
answer_relevancy = AnswerRelevancy(strictness=3)
context_precision = ContextPrecision()

RUN_CFG = RunConfig(
    max_workers=1,
    timeout=180,
    max_retries=1,
)


# ---------------- CHECKPOINT HELPERS ----------------

def load_jsonl(path):

    rows = {}

    if path.exists():

        with path.open(encoding="utf-8") as f:

            for line in f:

                if not line.strip():
                    continue

                row = json.loads(line)
                row_id = row["id"]

                # Merge previous partial checkpoints
                rows.setdefault(row_id, {}).update(row)

    return rows


def append_jsonl(path, row):

    with path.open("a", encoding="utf-8") as f:

        f.write(
            json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
        )


def clean(value):

    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value):
        return None

    return round(value, 3)


# ---------------- GENERATION ----------------

def phase_generate(dataset, max_new):

    completed = load_jsonl(GEN_FILE)

    pending = [
    q for q in dataset
    if (
        q["id"] not in completed
        or not str(
            completed[q["id"]].get("answer") or ""
        ).strip()
       )
    ]

    pending = pending[:max_new]

    print("\n========== GENERATION ==========")
    print("Total dataset:", len(dataset))
    print("Already generated:", len(completed))
    print("Remaining questions:", len(dataset) - len(completed))
    print("Generating this run:", len(pending))

    for i, q in enumerate(pending, 1):

        print(
            f"\n[{i}/{len(pending)}] "
            f"{q['question'][:65]}"
        )

        try:

            result = run_query(
                q["question"],
                ground_truth=q["ground_truth"],
            )

        except Exception as e:

            print("\nGeneration stopped:", e)
            print("Completed checkpoints are safe.")
            return

        latency = sum(
            sum(v) if isinstance(v, list) else v
            for v in result["latency_log"].values()
        )

        row = {
            "id": q["id"],
            "question": q["question"],
            "ground_truth": q["ground_truth"],
            "answerable": q["answerable"],
            "answer": result["answer"],
            "contexts": result["retrieved_docs"],
            "retries": result["retry_count"],
            "latency_sec": round(latency, 2),
            "gate_faithfulness": clean(
                result["eval_score"].get("faithfulness")
            ),
        }

        # Immediate generation checkpoint
        append_jsonl(GEN_FILE, row)

        print(
            "Saved checkpoint | retries:",
            result["retry_count"]
        )

    print("\nGeneration phase completed.")


# ---------------- RAGAS SCORING ----------------

def score_batch(rows, metric):

    ds = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
        "ground_truth": [r["ground_truth"] for r in rows],
    })

    return evaluate(
        ds,
        metrics=[metric],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RUN_CFG,
    )


# ---------------- RESUMABLE EVALUATION ----------------

def phase_evaluate():

    generated = load_jsonl(GEN_FILE)
    evaluated = load_jsonl(EVAL_FILE)

    print("\n========== RAGAS EVALUATION ==========")

    print("Generated questions:", len(generated))
    print("Previously evaluated:", len(evaluated))

    metric_objects = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
    }

    for metric_name, metric_object in metric_objects.items():

        # Context precision is evaluated only
        # for answerable questions.
        eligible = [
            row for row in generated.values()
            if metric_name != "context_precision"
            or row["answerable"]
        ]

        pending = [
            row for row in eligible
            if evaluated.get(row["id"], {}).get(metric_name) is None
        ]

        print(
            f"\n{metric_name}: "
            f"{len(pending)} questions remaining"
        )

        if not pending:
            print("Already completed. Skipping.")
            continue

        for start in range(0, len(pending), CHUNK_SIZE):

            chunk = pending[start:start + CHUNK_SIZE]

            print(
                f"\nScoring {metric_name}: "
                f"{start + 1}-{start + len(chunk)} "
                f"of {len(pending)}"
            )

            try:

                result = score_batch(
                    chunk,
                    metric_object,
                )

                for row, scores in zip(chunk, result.scores):

                    score = clean(
                        scores.get(metric_name)
                    )
                    raw_score = scores.get(metric_name)
                    score = clean(raw_score)

                    if score is None:
                        print("\nINVALID SCORE DETAILS")
                        print("ID:", row["id"])
                        print("Metric:", metric_name)
                        print("Raw score:", repr(raw_score))
                        print("Question:", row["question"])
                        print("Answer:", row["answer"])
                        print("Contexts:", row["contexts"])

                    # Save only this metric.
                    # Other completed metrics remain untouched.
                    append_jsonl(EVAL_FILE, {
                        "id": row["id"],
                        metric_name: score,
                    })

                    # Update in-memory checkpoint
                    evaluated.setdefault(row["id"], {})
                    evaluated[row["id"]][metric_name] = score

                    print(
                        f"Saved {metric_name}: "
                        f"{score} | {row['id']}"
                    )

            except Exception as e:

                print(
                    f"\n{metric_name} evaluation failed:",
                    e
                )

                print("Checkpoint preserved.")
                print("Run the same command again to resume.")

                return

    print("\nAll available evaluation metrics completed.")


# ---------------- FINAL REPORT ----------------

def report(dataset):

    generated = load_jsonl(GEN_FILE)
    evaluated = load_jsonl(EVAL_FILE)

    total = len(dataset)

    print("\n========== FINAL REPORT ==========")

    print(f"Generated: {len(generated)}/{total}")

    for metric in METRICS:

        # Context precision excludes unanswerable questions.
        generated_ids = set(generated.keys())

        eligible_ids = [
            q["id"] for q in dataset
            if q["id"] in generated_ids
            and (
                metric != "context_precision"
                or q["answerable"]
            )
        ]

        values = [
            evaluated.get(row_id, {}).get(metric)
            for row_id in eligible_ids
        ]

        valid = [
            v for v in values
            if v is not None
        ]

        avg = (
            sum(valid) / len(valid)
            if valid else float("nan")
        )

        print(
            f"{metric}: {avg:.3f} "
            f"({len(valid)}/{len(eligible_ids)} valid scores)"
        )

    print("\nGeneration retries:")

    retries = [
        row["retries"]
        for row in generated.values()
    ]

    print(
        "Average retries:",
        round(sum(retries) / len(retries), 2)
        if retries else 0
    )

    print(
        "Generated but not evaluated:",
        sum(
            1 for row_id in generated
            if any(
                evaluated.get(row_id, {}).get(m) is None
                for m in METRICS
                if m != "context_precision"
                or generated[row_id]["answerable"]
            )
        )
    )

    print("==================================")


# ---------------- MAIN ----------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-new",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--retry-nan",
        action="store_true",
    )

    parser.add_argument(
        "--generate-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_new < 0:
        parser.error("--max-new cannot be negative.")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(DATASET_FILE)

    if not CORPUS_FILE.exists():
        raise FileNotFoundError(CORPUS_FILE)

    dataset = json.loads(
        DATASET_FILE.read_text(encoding="utf-8")
    )

    if not INDEX_DIR.exists():
        print("\nBuilding FAISS index automatically...")

        build_index(
            [str(CORPUS_FILE)],
            index_path=str(INDEX_DIR),
        )

    init_pipeline(str(INDEX_DIR))

    phase_generate(
        dataset,
        args.max_new,
    )

    if not args.generate_only:
        phase_evaluate()

    report(dataset)