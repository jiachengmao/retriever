import json
import mteb
from sentence_transformers import SentenceTransformer
import os

model_name = "PaDaS-Lab/xlm-roberta-base-msmarco"
model = SentenceTransformer(model_name)

tasks = mteb.get_tasks(tasks=["WebFAQRetrieval"], languages=["uzb"])

print("Running evaluation on WebFAQRetrieval (uzb) subset...")

results = mteb.evaluate(
    model,
    tasks,
    encode_kwargs={"batch_size": 16}
)

task_result = results.task_results[0]
test_scores = task_result.scores.get("test", [])[0] if task_result.scores.get("test") else {}

ndcg10 = test_scores.get("ndcg_at_10", "N/A")
recall100 = test_scores.get("recall_at_100", "N/A")

print(f"NDCG@10: {ndcg10}")
print(f"Recall@100: {recall100}")

os.makedirs("results", exist_ok=True)

with open("results/baseline_results_uzb.json", "w") as f:
    json.dump(task_result.to_dict(), f, indent=4)

print("Evaluation completed. Results saved to results/baseline_results_uzb.json")