import argparse
import json
import logging
import os
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DenseRetriever:
    def __init__(self, model_path, batch_size=32):
        logger.info(f"Loading model from {model_path}...")
        self.model = SentenceTransformer(model_path)
        self.batch_size = batch_size
        self.corpus_embeddings = None
        self.doc_ids = []

    def build_index(self, corpus):
        logger.info(f"Encoding {len(corpus)} documents...")
        self.doc_ids = [str(doc["_id"]) for doc in corpus]
        
        corpus_texts = [(doc.get("title", "") + " " + doc.get("text", "")).strip() for doc in corpus]
        
        self.corpus_embeddings = self.model.encode(
            corpus_texts, 
            batch_size=self.batch_size, 
            show_progress_bar=True, 
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        logger.info("Index built successfully.")

    def search_all(self, queries, k=100):
        logger.info(f"Encoding {len(queries)} queries...")
        query_embeddings = self.model.encode(
            queries, 
            batch_size=self.batch_size, 
            show_progress_bar=True, 
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        logger.info("Performing semantic search...")
        # hits: list of list of {'corpus_id': int, 'score': float}
        hits = util.semantic_search(
            query_embeddings, 
            self.corpus_embeddings, 
            top_k=k, 
            score_function=util.dot_score
        )
        return hits

def evaluate_manual(model_path, output_file, language="hin", batch_size=32):

    logger.info(f"Loading WebFAQ data for language '{language}'...")
    queries_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-queries", split="test")
    qrels_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-qrels", split="test")
    corpus_dataset = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{language}-corpus", split="corpus")

    qrels = {}
    for qrel in qrels_dataset:
        qid = str(qrel["query-id"])
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][str(qrel["corpus-id"])] = int(qrel["score"])

    retriever = DenseRetriever(model_path, batch_size=batch_size)
    retriever.build_index(corpus_dataset)

    query_texts = [q["text"] for q in queries_dataset]
    query_ids = [str(q["_id"]) for q in queries_dataset]
    
    all_hits = retriever.search_all(query_texts, k=100)

    logger.info("Calculating metrics...")
    ndcg_at_10_scores = []
    recall_at_100_scores = []

    for i, hits in enumerate(all_hits):
        qid = query_ids[i]
        if qid not in qrels:
            continue
            
        relevant_docs = qrels[qid]
        
        # --- Recall@100 ---
        retrieved_relevant = 0
        for hit in hits:
            doc_id = retriever.doc_ids[hit['corpus_id']]
            if doc_id in relevant_docs:
                retrieved_relevant += 1
        
        recall = retrieved_relevant / len(relevant_docs) if len(relevant_docs) > 0 else 0
        recall_at_100_scores.append(recall)

        # --- NDCG@10 ---
        top_10_hits = hits[:10]
        dcg = 0.0
        for rank, hit in enumerate(top_10_hits):
            doc_id = retriever.doc_ids[hit['corpus_id']]
            if doc_id in relevant_docs:
                rel_score = relevant_docs[doc_id]
                dcg += (2**rel_score - 1) / np.log2(rank + 2)
        
        ideal_relevances = sorted(relevant_docs.values(), reverse=True)[:10]
        idcg = sum((2**rel - 1) / np.log2(rank + 2) for rank, rel in enumerate(ideal_relevances))
        
        ndcg = dcg / idcg if idcg > 0 else 0
        ndcg_at_10_scores.append(ndcg)

    avg_ndcg_10 = np.mean(ndcg_at_10_scores)
    avg_recall_100 = np.mean(recall_at_100_scores)

    model_name = os.path.basename(os.path.normpath(model_path))
    logger.info(f"\n=== Evaluation Results for {model_name} ===")
    logger.info(f"NDCG@10:    {avg_ndcg_10:.4f}")
    logger.info(f"Recall@100: {avg_recall_100:.4f}")

    results = {
        "model_path": model_path,
        "model_name": model_name,
        "metrics": {
            "ndcg@10": float(avg_ndcg_10),
            "recall@100": float(avg_recall_100)
        }
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manually evaluate a dense retriever on WebFAQ")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the SentenceTransformer model")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the JSON results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for encoding")
    
    args = parser.parse_args()
    evaluate_manual(args.model_path, args.output_file, batch_size=args.batch_size)