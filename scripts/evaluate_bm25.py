#!/usr/bin/env python3
"""Script to implement and evaluate BM25 baseline for multilingual retrieval"""

import argparse
import json
import logging
import os
import re
import numpy as np
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def preprocess_text(text):
    """Simple text preprocessing for BM25"""
    # Convert to lowercase and remove punctuation
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    # Tokenize by splitting on whitespace
    tokens = text.split()
    return tokens

class BM25Retriever:
    """BM25-based retrieval system"""
    def __init__(self):
        self.bm25 = None
        self.doc_ids = []

    def build_index(self, corpus):
        """Build BM25 index from corpus"""
        logger.info(f"Preprocessing {len(corpus)} documents for BM25...")
        self.doc_ids = []
        tokenized_docs = []

        for doc in tqdm(corpus, desc="Tokenizing corpus"):
            doc_id = str(doc["_id"])
            content = (doc.get("title", "") + " " + doc.get("text", "")).strip()
            self.doc_ids.append(doc_id)
            tokenized_docs.append(preprocess_text(content))

        self.bm25 = BM25Okapi(tokenized_docs)
        logger.info("BM25 index built successfully.")

    def search(self, query, k=100):
        """Search for similar documents using BM25"""
        if self.bm25 is None:
            raise ValueError("BM25 index not built.")
        tokenized_query = preprocess_text(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        return {self.doc_ids[idx]: float(scores[idx]) for idx in top_indices}

def evaluate_bm25(language="uzb", output_file=None):
    """Evaluate BM25 baseline on WebFAQ retrieval"""
    if output_file is None:
        output_file = f"results/bm25_webfaq_{language}_results.json"

    logger.info(f"Loading WebFAQ data for language '{language}'...")
    queries_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-queries", split="test")
    qrels_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-qrels", split="test")
    corpus_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-corpus", split="corpus")

    logger.info("Preparing qrels...")
    qrels = {}
    for qrel in qrels_dataset:
        qid = str(qrel["query-id"])
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][str(qrel["corpus-id"])] = int(qrel["score"])

    retriever = BM25Retriever()
    retriever.build_index(corpus_dataset)

    logger.info(f"Evaluating BM25 on {len(queries_dataset)} queries...")
    ndcg_at_10_scores = []
    recall_at_100_scores = []

    for query_data in tqdm(queries_dataset, desc="Evaluating queries"):
        qid = str(query_data["_id"])
        if qid not in qrels:
            continue
            
        relevant_docs = qrels[qid]
        results = retriever.search(query_data["text"], k=100)
        
        # Calculate Recall@100
        retrieved_relevant = sum(1 for doc_id in results if doc_id in relevant_docs)
        recall = retrieved_relevant / len(relevant_docs) if relevant_docs else 0
        recall_at_100_scores.append(recall)
        
        # Calculate NDCG@10
        top_10_results = list(results.items())[:10]
        dcg = 0.0
        for rank, (doc_id, score) in enumerate(top_10_results):
            if doc_id in relevant_docs:
                rel_score = relevant_docs[doc_id]
                dcg += (2**rel_score - 1) / np.log2(rank + 2)
        
        ideal_relevances = sorted(relevant_docs.values(), reverse=True)[:10]
        idcg = sum((2**rel - 1) / np.log2(rank + 2) for rank, rel in enumerate(ideal_relevances))
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_at_10_scores.append(ndcg)

    avg_ndcg_10 = np.mean(ndcg_at_10_scores)
    avg_recall_100 = np.mean(recall_at_100_scores)

    logger.info(f"\n=== BM25 Evaluation Results ({language}) ===")
    logger.info(f"NDCG@10:    {avg_ndcg_10:.4f}")
    logger.info(f"Recall@100: {avg_recall_100:.4f}")

    final_results = {
        "model_name": "BM25 (Baseline)",
        "language": language,
        "metrics": {
            "ndcg@10": float(avg_ndcg_10),
            "recall@100": float(avg_recall_100)
        }
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)
    logger.info(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BM25 baseline on WebFAQ")
    parser.add_argument("--language", type=str, default="uzb", help="Language subset code (e.g., uzb, hin)")
    parser.add_argument("--output_file", type=str, default=None, help="Path to save JSON results")
    args = parser.parse_args()

    evaluate_bm25(language=args.language, output_file=args.output_file)