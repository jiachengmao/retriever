#!/usr/bin/env python3
"""Script to implement and evaluate BM25 baseline for multilingual retrieval"""

from rank_bm25 import BM25Okapi
from datasets import load_dataset
import numpy as np
import logging
import json
import re
import os

logging.basicConfig(level=logging.INFO)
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
        self.documents = []
        self.doc_ids = []

    def build_index(self, corpus):
        """Build BM25 index from corpus"""
        logger.info("Preprocessing documents for BM25...")

        self.documents = []
        self.doc_ids = []
        tokenized_docs = []

        for doc in corpus:
            doc_id = str(doc["_id"])
            content = (doc.get("title", "") + " " + doc.get("text", "")).strip()
            
            self.doc_ids.append(doc_id)
            self.documents.append(content)
            tokenized_docs.append(preprocess_text(content))

        # Initialize BM25
        self.bm25 = BM25Okapi(tokenized_docs)

        logger.info(f"BM25 index built with {len(self.documents)} documents")

    def search(self, query, k=100):
        """Search for similar documents using BM25"""
        if self.bm25 is None:
            raise ValueError("BM25 index not built. Call build_index first.")

        # Preprocess query
        tokenized_query = preprocess_text(query)

        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k results
        top_indices = np.argsort(scores)[::-1][:k]

        results = {}
        for idx in top_indices:
            results[self.doc_ids[idx]] = float(scores[idx])

        return results


def evaluate_bm25_baseline():
    """Evaluate BM25 baseline on WebFAQ retrieval"""

    # Load WebFAQ data
    logger.info("Loading WebFAQ data...")
    language = "uzb"
    
    # Load datasets
    queries_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-queries", split="test")
    qrels_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-qrels", split="test")
    corpus_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-corpus", split="corpus")

    logger.info(f"Loaded {len(queries_dataset)} queries")
    logger.info(f"Loaded {len(corpus_dataset)} documents")

    # Initialize BM25 retriever
    retriever = BM25Retriever()
    retriever.build_index(corpus_dataset)

    # Evaluate
    logger.info(f"Evaluating BM25 on {len(queries_dataset)} queries...")

    ndcg_at_10 = []
    recall_at_100 = []

    for idx, query_data in enumerate(queries_dataset):
        query_id = query_data["_id"]
        query_text = query_data["text"]
        
        # Get relevant documents for this query
        relevant_docs = {}
        for qrel in qrels_dataset:
            if qrel["query-id"] == query_id:
                relevant_docs[str(qrel["corpus-id"])] = int(qrel["score"])
        
        if not relevant_docs:
            continue
            
        # Search using BM25
        results = retriever.search(query_text, k=100)
        
        # Calculate Recall@100
        retrieved_relevant = sum(1 for doc_id in results.keys() if doc_id in relevant_docs)
        recall = retrieved_relevant / len(relevant_docs) if relevant_docs else 0
        recall_at_100.append(recall)
        
        # Calculate NDCG@10
        top_10_results = list(results.items())[:10]
        dcg = 0
        for i, (doc_id, score) in enumerate(top_10_results):
            if doc_id in relevant_docs:
                rel = relevant_docs[doc_id]
                dcg += (2**rel - 1) / np.log2(i + 2)
        
        # Ideal DCG
        ideal_scores = sorted(relevant_docs.values(), reverse=True)[:10]
        idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(ideal_scores))
        
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_at_10.append(ndcg)

        if (idx + 1) % 20 == 0:
            logger.info(f"Processed {idx+1}/{len(queries_dataset)} queries")

    # Calculate metrics
    avg_ndcg_10 = np.mean(ndcg_at_10)
    avg_recall_100 = np.mean(recall_at_100)

    logger.info("\n=== BM25 Baseline Evaluation Results ===")
    logger.info(f"NDCG@10: {avg_ndcg_10:.4f}")
    logger.info(f"Recall@100: {avg_recall_100:.4f}")

    # Save results
    results = {
        'model': 'BM25',
        'dataset': f'WebFAQ-{language}',
        'num_queries': len(queries_dataset),
        'num_documents': len(corpus_dataset),
        'metrics': {
            'ndcg@10': float(avg_ndcg_10),
            'recall@100': float(avg_recall_100)
        }
    }

    os.makedirs('results', exist_ok=True)
    with open(f'results/bm25_webfaq_{language}_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to results/bm25_webfaq_{language}_results.json")

    return results


if __name__ == "__main__":
    bm25_results = evaluate_bm25_baseline()
    print("\nBM25 evaluation completed!")
    print(f"NDCG@10: {bm25_results['metrics']['ndcg@10']:.4f}")
    print(f"Recall@100: {bm25_results['metrics']['recall@100']:.4f}")