import json
import random
from datasets import load_dataset

# ---------------- CONFIG ----------------

SEED = 42
N_ANSWERABLE = 80
N_UNANSWERABLE = 20
N_TOTAL = 100

NO_ANSWER = (
    "The document does not contain information "
    "to answer this question."
)

rng = random.Random(SEED)

print("Loading SQuAD 2.0 training dataset...")

ds = load_dataset(
    "rajpurkar/squad_v2",
    split="train"
)

# ---------------- SELECT ARTICLES ----------------

titles = list(set(ds["title"]))
rng.shuffle(titles)

sub = None
selected_titles = []

for article_count in [8, 10, 12, 15, 20, 25, 30, 40]:

    selected_titles = titles[:article_count]
    selected_set = set(selected_titles)

    sub = ds.filter(
        lambda row: row["title"] in selected_set
    )

    answerable = [
        row for row in sub
        if row["answers"]["text"]
    ]

    unanswerable = [
        row for row in sub
        if not row["answers"]["text"]
    ]

    print(
        f"Articles: {article_count} | "
        f"Answerable: {len(answerable)} | "
        f"Unanswerable: {len(unanswerable)}"
    )

    if (
        len(answerable) >= N_ANSWERABLE
        and len(unanswerable) >= N_UNANSWERABLE
    ):
        break

else:
    raise ValueError(
        "Not enough questions. Increase article selection."
    )

# ---------------- SAMPLE QUESTIONS ----------------

rng.shuffle(answerable)
rng.shuffle(unanswerable)

picked = (
    answerable[:N_ANSWERABLE]
    + unanswerable[:N_UNANSWERABLE]
)

rng.shuffle(picked)

golden = []

for row in picked:

    has_answer = bool(row["answers"]["text"])

    golden.append({
        "id": row["id"],
        "title": row["title"],
        "question": row["question"],
        "answerable": has_answer,
        "ground_truth": (
            row["answers"]["text"][0]
            if has_answer
            else NO_ANSWER
        )
    })

assert len(golden) == N_TOTAL

# ---------------- SAVE GOLDEN DATASET ----------------

with open(
    "golden_squad_100.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        golden,
        f,
        indent=2,
        ensure_ascii=False
    )

# ---------------- SAVE CORPUS ----------------

contexts = sorted(set(sub["context"]))

with open(
    "corpus.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("\n\n".join(contexts))

# ---------------- SUMMARY ----------------

print("\n" + "=" * 45)
print("DATASET GENERATION COMPLETED")
print("=" * 45)

print("Total questions:", len(golden))
print(
    "Answerable:",
    sum(q["answerable"] for q in golden)
)
print(
    "Unanswerable:",
    sum(not q["answerable"] for q in golden)
)
print("Selected articles:", len(selected_titles))
print("Corpus passages:", len(contexts))

print("\nGenerated files:")
print("1. golden_squad_100.json")
print("2. corpus.txt")

print("\nReady for RAG evaluation!")