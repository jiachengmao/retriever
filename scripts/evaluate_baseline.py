import json
import mteb
import os
import argparse
from sentence_transformers import SentenceTransformer

def evaluate_baseline(language="uzb", output_file="results/baseline_results_uzb.json"):
    model_name = "PaDaS-Lab/xlm-roberta-base-msmarco"
    print(f"Loading baseline model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Running evaluation on WebFAQRetrieval ({language}) subset...")
    tasks = mteb.get_tasks(tasks=["WebFAQRetrieval"], languages=[language])

    results = mteb.evaluate(
        model,
        tasks,
        encode_kwargs={"batch_size": 32}
    )

    if hasattr(results, 'task_results'):
        task_result = results.task_results[0]
    else:
        task_result = results[0]

    test_scores = task_result.scores.get("test", [])[0]

    ndcg10 = test_scores.get("ndcg_at_10", 0)
    recall100 = test_scores.get("recall_at_100", 0)

    print(f"\n=== Baseline Evaluation Results ({language}) ===")
    print(f"NDCG@10:    {ndcg10:.4f}")
    print(f"Recall@100: {recall100:.4f}")

    final_results = {
        "model_name": "XLM-R Base (Pretrained)",
        "language": language,
        "metrics": {
            "ndcg@10": float(ndcg10),
            "recall@100": float(recall100)
        }
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(final_results, f, indent=2)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baseline XLM-R model on WebFAQ")
    parser.add_argument("--language", type=str, default="uzb", help="Language code for evaluation (default: uzb)")
    parser.add_argument("--output_file", type=str, default="results/baseline_results_uzb.json", help="Path to save the JSON results")
    args = parser.parse_args()
    
    evaluate_baseline(language=args.language, output_file=args.output_file)