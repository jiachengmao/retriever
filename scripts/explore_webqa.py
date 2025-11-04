#!/usr/bin/env python3
"""Script to explore the WebFAQ dataset structure"""

from datasets import load_dataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def explore_webqa_dataset():
    """Explore the WebFAQ dataset structure and statistics"""

    try:
        # Load the WebFAQ dataset - we need to specify a config
        # Let's start with English to understand the structure
        logger.info("Loading WebFAQ dataset (English configuration)...")

        # Load English corpus, queries, and qrels
        corpus = load_dataset("PaDaS-Lab/webfaq-retrieval", "eng-corpus")
        queries = load_dataset("PaDaS-Lab/webfaq-retrieval", "eng-queries")
        qrels = load_dataset("PaDaS-Lab/webfaq-retrieval", "eng-qrels")

        # Print dataset structure
        logger.info("\n=== DATASET STRUCTURE ===")
        logger.info(f"Corpus splits: {list(corpus.keys())}")
        logger.info(f"Queries splits: {list(queries.keys())}")
        logger.info(f"Qrels splits: {list(qrels.keys())}")

        # Explore corpus
        logger.info("\n=== CORPUS ===")
        for split_name, split_data in corpus.items():
            logger.info(f"{split_name.upper()} split: {len(split_data)} documents")
            if len(split_data) > 0:
                first_doc = split_data[0]
                logger.info("First document structure:")
                for key, value in first_doc.items():
                    if isinstance(value, (str, int, float, bool)):
                        truncated_value = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                        logger.info(f"  {key}: {truncated_value}")
                    else:
                        logger.info(f"  {key}: {type(value)}")

        # Explore queries
        logger.info("\n=== QUERIES ===")
        for split_name, split_data in queries.items():
            logger.info(f"{split_name.upper()} split: {len(split_data)} queries")
            if len(split_data) > 0:
                first_query = split_data[0]
                logger.info("First query structure:")
                for key, value in first_query.items():
                    if isinstance(value, (str, int, float, bool)):
                        truncated_value = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                        logger.info(f"  {key}: {truncated_value}")
                    else:
                        logger.info(f"  {key}: {type(value)}")

        # Explore qrels
        logger.info("\n=== QRELS (Relevance Judgments) ===")
        for split_name, split_data in qrels.items():
            logger.info(f"{split_name.upper()} split: {len(split_data)} relevance judgments")
            if len(split_data) > 0:
                first_qrel = split_data[0]
                logger.info("First qrel structure:")
                for key, value in first_qrel.items():
                    logger.info(f"  {key}: {value}")

        # Get statistics
        logger.info("\n=== STATISTICS ===")

        # Corpus statistics
        total_docs = sum(len(split_data) for split_data in corpus.values())
        logger.info(f"Total documents in corpus: {total_docs}")

        # Query statistics
        train_queries = queries.get('train', [])
        test_queries = queries.get('test', [])
        if train_queries:
            avg_query_length = sum(len(q['text'].split()) for q in train_queries) / len(train_queries)
            logger.info(f"Average train query length: {avg_query_length:.2f} words")

        if test_queries:
            avg_query_length = sum(len(q['text'].split()) for q in test_queries) / len(test_queries)
            logger.info(f"Average test query length: {avg_query_length:.2f} words")

        # Qrels statistics
        train_qrels = qrels.get('train', [])
        test_qrels = qrels.get('test', [])
        if train_qrels:
            logger.info(f"Train relevance judgments: {len(train_qrels)}")
        if test_qrels:
            logger.info(f"Test relevance judgments: {len(test_qrels)}")

        return {
            'corpus': corpus,
            'queries': queries,
            'qrels': qrels
        }

    except Exception as e:
        logger.error(f"Error loading WebFAQ dataset: {e}")
        # Try to provide helpful information about the dataset
        logger.info("\nWebFAQ dataset information:")
        logger.info("- Dataset card: https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval")
        logger.info("- Contains multilingual retrieval data with separate corpus, queries, and qrels")
        logger.info("- Available languages: ara, aze, ben, bul, cat, ces, dan, deu, ell, eng, est, fas, fin, fra, heb, hin, hrv, hun, ind, isl, ita, jpn, kat, kaz, kor, lav, lit, mar, msa, nld, nor, pol, por, ron, rus, slk, slv, spa, sqi, srp, swe, tgl, tha, tur, ukr, urd, uzb, vie, zho")
        logger.info("- Each language has: {lang}-corpus, {lang}-queries, {lang}-qrels")
        logger.info("- Example usage: load_dataset('PaDaS-Lab/webfaq-retrieval', 'eng-corpus')")
        raise


if __name__ == "__main__":
    dataset = explore_webqa_dataset()
    print("\nWebFAQ dataset exploration completed successfully!")