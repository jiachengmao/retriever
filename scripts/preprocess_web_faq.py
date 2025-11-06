#!/usr/bin/env python3
"""
Preprocess WebFAQ Dataset for XLM-R Fine-tuning
Extract Question-Answer pairs from the 20 largest language subsets
(Parallelized version with optimized saving)
"""

import logging
import os
import json
import concurrent.futures
from datasets import load_dataset, Dataset
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
CONFIG = {
    'output_dir': 'web_faq_processed',
    'samples_per_language': 5000,  # Number of QA pairs to sample per language
    'max_workers': min(12, (os.cpu_count() or 1) * 2)
}

# Top 20 languages in WebFAQ dataset
TOP_20_LANGUAGES = [
    'eng', 'deu', 'fra', 'spa', 'ita', 'por', 'nld', 'rus', 'pol', 'tur',
    'ara', 'jpn', 'kor', 'zho', 'hin', 'ben', 'urd', 'fas', 'vie', 'tha'
]

def load_qa_pairs_for_language(lang: str, max_samples: int) -> list:
    """
    Load and sample Question-Answer pairs for a specific language
    
    Args:
        lang: Language code (e.g., 'eng', 'deu')
        max_samples: Maximum number of QA pairs to sample
        
    Returns:
        List of QA pair dictionaries
    """
    try:
        logger.info(f"Starting load for language: {lang}")
        
        # Load dataset splits for the language
        corpus_ds = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-corpus")
        queries_ds = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-queries")
        qrels_ds = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-qrels")

        # Extract training data
        train_queries = queries_ds.get('train', [])
        train_corpus = corpus_ds.get('corpus', [])
        train_qrels = qrels_ds.get('train', [])

        if not train_queries or not train_corpus or not train_qrels:
            logger.warning(f"No training data found for language {lang}")
            return []

        # Create mappings for efficient lookup
        query_map = {q['_id']: q['text'] for q in train_queries}
        corpus_map = {c['_id']: c['text'] for c in train_corpus}

        # Build QA pairs from relevance judgments
        qa_pairs = []
        for qrel in train_qrels:
            query_id = qrel['query-id']
            doc_id = qrel['corpus-id']

            if query_id in query_map and doc_id in corpus_map:
                qa_pairs.append({
                    'question': query_map[query_id],
                    'answer': corpus_map[doc_id],
                    'language': lang
                })

        # Random sampling if we have more pairs than needed
        if len(qa_pairs) > max_samples:
            logger.info(f"Sampling {max_samples} from {len(qa_pairs)} available pairs for {lang}")
            indices = np.random.choice(len(qa_pairs), max_samples, replace=False)
            qa_pairs = [qa_pairs[i] for i in indices]
        else:
            logger.info(f"Using all {len(qa_pairs)} available pairs for {lang}")

        logger.info(f"Finished load for language: {lang}")
        return qa_pairs

    except Exception as e:
        logger.error(f"Error loading language {lang}: {str(e)}")
        return []

def create_multilingual_dataset():
    """
    Create multilingual dataset by sampling QA pairs from all 20 languages
    (Uses ThreadPoolExecutor for parallel processing and optimized saving)
    """
    logger.info(f"Creating multilingual WebFAQ dataset using up to {CONFIG['max_workers']} workers...")
    
    all_qa_pairs = []
    language_stats = {}
    
    # Use ThreadPoolExecutor to process languages in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG['max_workers']) as executor:
        future_to_lang = {
            executor.submit(load_qa_pairs_for_language, lang, CONFIG['samples_per_language']): lang
            for lang in TOP_20_LANGUAGES
        }
        
        for future in concurrent.futures.as_completed(future_to_lang):
            lang = future_to_lang[future]
            try:
                qa_pairs = future.result()
                all_qa_pairs.extend(qa_pairs)
                language_stats[lang] = len(qa_pairs)
                logger.info(f"Completed and aggregated {lang}: {len(qa_pairs)} QA pairs")
            except Exception as exc:
                logger.error(f"Language {lang} generated an exception: {exc}")
                language_stats[lang] = 0

    # --- This part is sequential again ---
    
    logger.info("All languages processed. Aggregating results into Hugging Face dataset...")
    
    # Create Hugging Face dataset from all collected pairs
    dataset = Dataset.from_list(all_qa_pairs)
    
    # Create a descriptive name based on sample size
    samples_count = CONFIG['samples_per_language']
    output_folder_name = f"multilingual_web_faq_{samples_count}_samples"
    stats_file_name = f"dataset_statistics_{samples_count}_samples.json"

    # Define paths
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_path = os.path.join(CONFIG['output_dir'], output_folder_name)
    stats_path = os.path.join(CONFIG['output_dir'], stats_file_name)

    # Save dataset to the new descriptive path
    dataset.save_to_disk(output_path)
    
    # Save dataset statistics
    stats = {
        'total_qa_pairs': len(dataset),
        'samples_per_language': samples_count,
        'languages_processed': len(TOP_20_LANGUAGES),
        'language_distribution': language_stats,
        'language_codes': TOP_20_LANGUAGES,
        'dataset_path': output_path
    }
    
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    logger.info("=" * 60)
    logger.info("Dataset creation completed!")
    logger.info(f"Total QA pairs: {len(dataset)}")
    logger.info(f"Languages processed: {len(TOP_20_LANGUAGES)}")
    logger.info(f"Dataset saved to: {output_path}")
    logger.info(f"Statistics saved to: {stats_path}")
    
    return dataset

if __name__ == "__main__":
    create_multilingual_dataset()