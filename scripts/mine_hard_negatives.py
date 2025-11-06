#!/usr/bin/env python3
"""
Mine Hard Negatives using BM25 algorithm
Find question-answer pairs that BM25 misclassifies as relevant but are actually not relevant
"""

import logging
import os
import json
from datasets import load_from_disk, Dataset
from rank_bm25 import BM25Okapi
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HardNegativeMiner:
    def __init__(self, dataset, language='portuguese'):
        self.dataset = dataset
        self.language = language
        self.bm25_index = None
        self.all_answers = None
        
    def preprocess_text(self, text):
        """Basic text preprocessing for BM25"""
        if not text:
            return ""
        # Convert to lowercase and simple tokenization
        return text.lower().split()
    
    def build_bm25_index(self):
        """Build BM25 index from all answers in the dataset"""
        logger.info("Building BM25 index from all answers...")
        
        # Extract all unique answers for BM25 corpus
        self.all_answers = list(set(self.dataset['positive']))
        logger.info(f"Total unique answers in corpus: {len(self.all_answers)}")
        
        # Tokenize all answers for BM25
        tokenized_corpus = [self.preprocess_text(answer) for answer in self.all_answers]
        
        # Create BM25 index
        self.bm25_index = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built successfully")
        
        return self.bm25_index
    
    def find_hard_negatives_for_query(self, query, true_answer, top_k=50, score_threshold=10.0):
        """
        Find hard negatives for a specific query
        
        Args:
            query: The anchor question
            true_answer: The correct answer that should be excluded
            top_k: Number of top BM25 results to consider
            score_threshold: Minimum BM25 score to consider as potential hard negative
            
        Returns:
            List of hard negative answers
        """
        if self.bm25_index is None:
            raise ValueError("BM25 index not built. Call build_bm25_index() first.")
        
        # Tokenize query
        tokenized_query = self.preprocess_text(query)
        
        if not tokenized_query:
            return []
        
        # Get BM25 scores for all documents
        bm25_scores = self.bm25_index.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(bm25_scores)[::-1][:top_k]
        
        hard_negatives = []
        for idx in top_indices:
            candidate_answer = self.all_answers[idx]
            score = bm25_scores[idx]
            
            # Skip if it's the true answer
            if candidate_answer == true_answer:
                continue
                
            # Consider as hard negative if BM25 gives high score but it's not the true answer
            if score > score_threshold:
                hard_negatives.append({
                    'answer': candidate_answer,
                    'bm25_score': float(score),
                    'is_hard_negative': True
                })
        
        # Sort by BM25 score (descending)
        hard_negatives.sort(key=lambda x: x['bm25_score'], reverse=True)
        
        return hard_negatives[:5]  # Return top 5 hardest negatives
    
    def mine_all_hard_negatives(self, output_path=None, sample_size=None):
        """
        Mine hard negatives for all queries in the dataset
        
        Args:
            output_path: Path to save the enhanced dataset
            sample_size: If provided, only process a sample of the data
            
        Returns:
            Enhanced dataset with hard negatives
        """
        logger.info("Starting hard negative mining for all queries...")
        
        # Build BM25 index if not already built
        if self.bm25_index is None:
            self.build_bm25_index()
        
        # Select subset if sample_size provided
        if sample_size and sample_size < len(self.dataset):
            processing_dataset = self.dataset.select(range(sample_size))
            logger.info(f"Processing sample of {sample_size} examples")
        else:
            processing_dataset = self.dataset
        
        enhanced_data = []
        stats = {
            'total_processed': 0,
            'with_hard_negatives': 0,
            'avg_hard_negatives_per_query': 0
        }
        
        # Process each query
        for i, example in enumerate(tqdm(processing_dataset, desc="Mining Hard Negatives")):
            query = example['anchor']
            true_answer = example['positive']
            
            hard_negatives = self.find_hard_negatives_for_query(query, true_answer)
            
            stats['total_processed'] += 1
            
            if hard_negatives:
                stats['with_hard_negatives'] += 1
                stats['avg_hard_negatives_per_query'] += len(hard_negatives)
                
                # Create enhanced example
                enhanced_example = {
                    'anchor': query,
                    'positive': true_answer,
                    'hard_negative': hard_negatives[0]['answer'],  # Use the top hard negative
                    'hard_negative_score': hard_negatives[0]['bm25_score'],
                    'all_hard_negatives': hard_negatives  # Store all for analysis
                }
                enhanced_data.append(enhanced_example)
        
        # Calculate statistics
        if stats['with_hard_negatives'] > 0:
            stats['avg_hard_negatives_per_query'] /= stats['with_hard_negatives']
        
        logger.info("Hard Negative Mining Statistics:")
        logger.info(f"  Total queries processed: {stats['total_processed']}")
        logger.info(f"  Queries with hard negatives: {stats['with_hard_negatives']}")
        logger.info(f"  Success rate: {stats['with_hard_negatives']/stats['total_processed']*100:.1f}%")
        logger.info(f"  Average hard negatives per query: {stats['avg_hard_negatives_per_query']:.2f}")
        
        # Create enhanced dataset
        enhanced_dataset = Dataset.from_list(enhanced_data)
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            enhanced_dataset.save_to_disk(output_path)
            logger.info(f"Enhanced dataset saved to: {output_path}")
            
            # Save statistics
            stats_path = output_path.replace('.', '_stats.')
            with open(f"{stats_path}.json", 'w') as f:
                json.dump(stats, f, indent=2)
            logger.info(f"Statistics saved to: {stats_path}.json")
        
        return enhanced_dataset, stats

def analyze_hard_negatives(enhanced_dataset):
    """Analyze the mined hard negatives"""
    logger.info("Analyzing hard negatives...")
    
    # Calculate average BM25 score for hard negatives
    hard_negative_scores = [ex['hard_negative_score'] for ex in enhanced_dataset]
    avg_score = np.mean(hard_negative_scores)
    max_score = np.max(hard_negative_scores)
    min_score = np.min(hard_negative_scores)
    
    logger.info("Hard Negative Analysis:")
    logger.info(f"  Average BM25 score: {avg_score:.2f}")
    logger.info(f"  Max BM25 score: {max_score:.2f}")
    logger.info(f"  Min BM25 score: {min_score:.2f}")
    
    # Show some examples
    logger.info("Sample Hard Negative Examples:")
    for i in range(min(3, len(enhanced_dataset))):
        example = enhanced_dataset[i]
        logger.info(f"  Example {i+1}:")
        logger.info(f"    Query: {example['anchor'][:80]}...")
        logger.info(f"    True Answer: {example['positive'][:80]}...")
        logger.info(f"    Hard Negative: {example['hard_negative'][:80]}...")
        logger.info(f"    BM25 Score: {example['hard_negative_score']:.2f}")
        logger.info("")

def main():
    """Main pipeline for hard negative mining"""
    # Configuration
    CONFIG = {
        'input_dataset_path': 'web_faq_processed/multilingual_web_faq_500_samples',
        'output_dataset_path': 'web_faq_processed/multilingual_web_faq_with_hn',
        'sample_size': None,
    }
    
    logger.info("Starting Hard Negative Mining Pipeline...")
    
    try:
        # Load dataset
        logger.info(f"Loading dataset from: {CONFIG['input_dataset_path']}")
        dataset = load_from_disk(CONFIG['input_dataset_path'])
        logger.info(f"Loaded dataset with {len(dataset)} examples")
        
        # Initialize miner
        miner = HardNegativeMiner(dataset)
        
        # Mine hard negatives
        enhanced_dataset, stats = miner.mine_all_hard_negatives(
            output_path=CONFIG['output_dataset_path'],
            sample_size=CONFIG['sample_size']
        )
        
        # Analyze results
        analyze_hard_negatives(enhanced_dataset)
        
        logger.info("Hard negative mining completed successfully!")
        
    except Exception as e:
        logger.error(f"Hard negative mining failed: {e}")
        raise

if __name__ == "__main__":
    main()