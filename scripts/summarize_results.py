import argparse
import json
import os
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def load_result(filepath, default_name="Unknown Model"):
    """Load evaluation result from a JSON file and return a dictionary of relevant metrics."""
    if not os.path.exists(filepath):
        logger.warning(f"⚠️  File not found: {filepath}")
        return None

    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # retrieve relevant fields
        metrics = data.get("metrics", {})
        return {
            "Model": data.get("model_name", default_name),
            "Language": data.get("language", "n/a"),
            "NDCG@10": metrics.get("ndcg@10", 0.0),
            "Recall@100": metrics.get("recall@100", 0.0)
        }
    except Exception as e:
        logger.error(f"❌ Error reading {filepath}: {e}")
        return None

def main(language="uzb", output_dir="results"):
    logger.info(f"📊 Summarizing results for language: '{language}'\n")

    # Define the list of files to check (in the desired display order)
    files_to_check = [
        (f"{output_dir}/bm25_webfaq_{language}_results.json", "BM25 (Baseline)"),
        (f"{output_dir}/baseline_{language}_results.json", "XLM-R Base (Pretrained)"),
        (f"{output_dir}/simple_ft_{language}_results.json", "XLM-R (Simple FT)"),
        (f"{output_dir}/hn_ft_{language}_results.json", "XLM-R (HN FT)"),
    ]

    results_data = []
    for filepath, default_name in files_to_check:
        res = load_result(filepath, default_name)
        if res:
            # If the JSON does not have a language field, fill it in manually
            if res["Language"] == "n/a":
                res["Language"] = language
            results_data.append(res)

    if not results_data:
        logger.error("No result files found. Please run evaluations first.")
        return

    # Create DataFrame
    df = pd.DataFrame(results_data)
    
    cols = ["Model", "NDCG@10", "Recall@100"]
    df = df[cols]

    print(f"=== Final Retrieval Evaluation Results ({language}) ===")
    try:
        # If tabulate is installed, display will be nicer
        print(df.to_markdown(index=False, floatfmt=".4f"))
    except ImportError:
        print(df.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))

    # Save as CSV for reporting
    csv_path = os.path.join(output_dir, f"final_comparison_{language}.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"\n✅ Summary table saved to: {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize evaluation results into a table")
    parser.add_argument("--language", type=str, default="uzb", help="Language code to summarize (e.g., uzb, hin)")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory containing result JSONs")
    args = parser.parse_args()

    main(language=args.language, output_dir=args.output_dir)