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
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
CONFIG = {
    'output_dir': 'web_faq_processed',
    'samples_per_language': 3000,  # Number of QA pairs to sample per language
    'max_workers': min(8, (os.cpu_count() or 1)),  # Reduce number of worker threads to avoid memory issues
    'min_text_length': 10,  # Minimum text length
    'max_text_length': 1000  # Maximum text length
}

# Top 20 languages in WebFAQ dataset
TOP_20_LANGUAGES = [
    'eng', 'deu', 'fra', 'spa', 'ita', 'por', 'nld', 'rus', 'pol', 'tur',
    'ara', 'jpn', 'kor', 'zho', 'hin', 'ben', 'urd', 'fas', 'vie', 'tha'
]

def validate_qa_pair(qa_pair: Dict[str, str]) -> bool:
    """ Validate a QA pair based on basic criteria """
    question = qa_pair.get('question', '').strip()
    answer = qa_pair.get('answer', '').strip()
    language = qa_pair.get('language', '').strip()

    # Check basic fields
    if not question or not answer or not language:
        return False

    # Check text length
    if (len(question) < CONFIG['min_text_length'] or
        len(answer) < CONFIG['min_text_length'] or
        len(question) > CONFIG['max_text_length'] or
        len(answer) > CONFIG['max_text_length']):
        return False

    # Check for valid content (not just whitespace or special characters)
    if (question.isspace() or answer.isspace() or
        all(not c.isalnum() for c in question) or
        all(not c.isalnum() for c in answer)):
        return False
    
    return True

def load_qa_pairs_for_language(lang: str, max_samples: int) -> List[Dict[str, Any]]:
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

        query_map = {}
        for q in train_queries:
            if '_id' in q and 'text' in q:
                query_map[q['_id']] = q['text']
        
        corpus_map = {}
        for c in train_corpus:
            if '_id' in c and 'text' in c:
                corpus_map[c['_id']] = c['text']

        qa_pairs = []
        seen_pairs = set()  # Avoid duplicates
        
        for qrel in train_qrels:
            if 'query-id' not in qrel or 'corpus-id' not in qrel:
                continue
                
            query_id = qrel['query-id']
            doc_id = qrel['corpus-id']

            if query_id in query_map and doc_id in corpus_map:
                question = query_map[query_id].strip()
                answer = corpus_map[doc_id].strip()

                # Create QA pair and validate
                qa_pair = {
                    'question': question,
                    'answer': answer,
                    'language': lang
                }

                pair_key = f"{question[:100]}|{answer[:100]}"  # Simple deduplication key
                if validate_qa_pair(qa_pair) and pair_key not in seen_pairs:
                    qa_pairs.append(qa_pair)
                    seen_pairs.add(pair_key)

        # Random sampling (if needed)
        if len(qa_pairs) > max_samples:
            logger.info(f"Sampling {max_samples} from {len(qa_pairs)} available pairs for {lang}")
            indices = np.random.choice(len(qa_pairs), max_samples, replace=False)
            sampled_pairs = [qa_pairs[i] for i in indices]
        else:
            sampled_pairs = qa_pairs
            logger.info(f"Using all {len(qa_pairs)} available pairs for {lang}")

        valid_pairs = [pair for pair in sampled_pairs if validate_qa_pair(pair)]
        logger.info(f"Finished load for {lang}: {len(valid_pairs)} valid QA pairs")
        
        return valid_pairs

    except Exception as e:
        logger.error(f"Error loading language {lang}: {str(e)}")
        return []

def create_multilingual_dataset():
    """
    Create multilingual dataset by sampling QA pairs from all 20 languages
    """
    logger.info(f"Creating multilingual WebFAQ dataset using up to {CONFIG['max_workers']} workers...")
    
    all_qa_pairs = []
    language_stats = {}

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

    logger.info("All languages processed. Aggregating results into Hugging Face dataset...")
    
    initial_count = len(all_qa_pairs)
    all_qa_pairs = [pair for pair in all_qa_pairs if validate_qa_pair(pair)]
    logger.info(f"Filtered {initial_count - len(all_qa_pairs)} invalid QA pairs")
    
    if not all_qa_pairs:
        logger.error("No valid QA pairs collected!")
        return None
    
    dataset = Dataset.from_list(all_qa_pairs)
    
    samples_count = CONFIG['samples_per_language']
    output_folder_name = f"multilingual_web_faq_{samples_count}_samples"
    stats_file_name = f"dataset_statistics_{samples_count}_samples.json"

    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    output_path = os.path.join(CONFIG['output_dir'], output_folder_name)
    stats_path = os.path.join(CONFIG['output_dir'], stats_file_name)

    dataset.save_to_disk(output_path)
    
    stats = {
        'total_qa_pairs': len(dataset),
        'samples_per_language': samples_count,
        'languages_processed': len(TOP_20_LANGUAGES),
        'language_distribution': language_stats,
        'language_codes': TOP_20_LANGUAGES,
        'dataset_path': output_path,
        'valid_languages': [lang for lang, count in language_stats.items() if count > 0]
    }
    
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    logger.info("=" * 60)
    logger.info("Dataset creation completed!")
    logger.info(f"Total QA pairs: {len(dataset)}")
    logger.info(f"Languages with data: {len([c for c in language_stats.values() if c > 0])}")
    logger.info(f"Dataset saved to: {output_path}")
    logger.info(f"Statistics saved to: {stats_path}")
    
    for lang, count in sorted(language_stats.items(), key=lambda x: x[1], reverse=True):
        logger.info(f"  {lang}: {count} pairs")
    
    return dataset

if __name__ == "__main__":
    create_multilingual_dataset()