#!/usr/bin/env python3
"""
Test fine-tuning script for XLM-RoBERTa on WebFAQ dataset

This is a lightweight version for testing the fine-tuning pipeline
on a small subset of data.
"""

import logging
import os
import json
from typing import List, Dict
from datasets import load_dataset, Dataset
from sentence_transformers import SentenceTransformer, losses, models
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Test configuration - smaller for quick testing
TEST_CONFIG = {
    'model_name': 'PaDaS-Lab/xlm-roberta-base-msmarco',
    'output_dir': 'models/test_fine_tuned_xlm_roberta',
    'batch_size': 4,  # Smaller batch size for testing
    'epochs': 1,      # Just 1 epoch for testing
    'warmup_steps': 50,
    'learning_rate': 2e-5,
    'max_seq_length': 128,  # Shorter sequences for testing
    'num_negatives': 2,     # Fewer negatives for testing
    'samples_per_language': 50,  # Very small sample size for testing
}

TEST_LANGUAGES = ['uzb'] 
def load_qa_pairs_for_language(lang: str, max_samples: int = None) -> List[Dict]:
    """Load QA pairs for a specific language from WebFAQ dataset"""

    try:
        logger.info(f"Loading QA pairs for language: {lang}")

        # Load corpus, queries, and qrels
        corpus = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-corpus")
        queries = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-queries")
        qrels = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-qrels")

        # Get train split data
        train_queries = queries.get('train', [])
        train_corpus = corpus.get('corpus', [])  # Corpus only has 'corpus' split
        train_qrels = qrels.get('train', [])

        if not train_queries or not train_corpus or not train_qrels:
            logger.warning(f"No training data found for language {lang}")
            return []

        # Create mapping for quick lookup
        query_map = {q['_id']: q['text'] for q in train_queries}
        corpus_map = {c['_id']: c['text'] for c in train_corpus}

        # Extract positive QA pairs
        qa_pairs = []
        for qrel in train_qrels:
            query_id = qrel['query-id']
            doc_id = qrel['corpus-id']

            if query_id in query_map and doc_id in corpus_map:
                qa_pairs.append({
                    'query': query_map[query_id],
                    'answer': corpus_map[doc_id],
                    'language': lang,
                    'query_id': query_id,
                    'answer_id': doc_id
                })

        # Sample if needed
        if max_samples and len(qa_pairs) > max_samples:
            qa_pairs = np.random.choice(qa_pairs, max_samples, replace=False).tolist()

        logger.info(f"Loaded {len(qa_pairs)} QA pairs for {lang}")
        return qa_pairs

    except Exception as e:
        logger.error(f"Error loading language {lang}: {e}")
        return []

def create_training_data() -> Dataset:
    """Create training dataset by sampling from test languages"""

    all_qa_pairs = []

    for lang in TEST_LANGUAGES:
        qa_pairs = load_qa_pairs_for_language(
            lang,
            max_samples=TEST_CONFIG['samples_per_language']
        )
        all_qa_pairs.extend(qa_pairs)

    logger.info(f"Total QA pairs collected: {len(all_qa_pairs)}")

    # Convert to HuggingFace dataset
    dataset = Dataset.from_list(all_qa_pairs)

    # Save dataset info
    os.makedirs('results', exist_ok=True)
    with open('results/test_training_dataset_info.json', 'w') as f:
        json.dump({
            'total_samples': len(all_qa_pairs),
            'languages_used': TEST_LANGUAGES,
            'samples_per_language': TEST_CONFIG['samples_per_language'],
            'languages_distribution': {
                lang: len([p for p in all_qa_pairs if p['language'] == lang])
                for lang in TEST_LANGUAGES
            }
        }, f, indent=2)

    return dataset

def prepare_negative_samples(dataset: Dataset) -> Dataset:
    """Prepare negative samples for contrastive learning"""

    logger.info("Preparing negative samples...")

    # Group by language for in-batch negatives
    language_groups = {}
    for item in dataset:
        lang = item['language']
        if lang not in language_groups:
            language_groups[lang] = []
        language_groups[lang].append(item)

    # Create training examples with negatives
    training_examples = []

    for lang, items in language_groups.items():
        # For each positive pair, sample negatives from the same language
        answers = [item['answer'] for item in items]

        for i, item in enumerate(items):
            # Positive pair
            positive_example = {
                'anchor': item['query'],
                'positive': item['answer'],
                'language': lang
            }

            # Sample negatives (excluding the positive)
            if len(answers) > 1:
                negative_indices = np.random.choice(
                    [j for j in range(len(answers)) if j != i],
                    min(TEST_CONFIG['num_negatives'], len(answers) - 1),
                    replace=False
                )
                negative_examples = [answers[idx] for idx in negative_indices]
            else:
                negative_examples = []

            positive_example['negatives'] = negative_examples

            training_examples.append(positive_example)

    logger.info(f"Created {len(training_examples)} training examples with negatives")
    return Dataset.from_list(training_examples)

class MultipleNegativesRankingLossDataset:
    """Custom dataset for MultipleNegativesRankingLoss"""

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            'anchor': example['anchor'],
            'positive': example['positive'],
            'negatives': example['negatives']
        }

def create_collate_fn(batch):
    """Custom collate function for the dataloader"""
    anchors = [item['anchor'] for item in batch]
    positives = [item['positive'] for item in batch]

    # Flatten negatives
    negatives = []
    for item in batch:
        negatives.extend(item['negatives'])

    return {
        'anchors': anchors,
        'positives': positives,
        'negatives': negatives
    }

def setup_model():
    """Setup the XLM-RoBERTa model for fine-tuning"""

    logger.info(f"Loading model: {TEST_CONFIG['model_name']}")

    # Load the base model
    word_embedding_model = models.Transformer(
        TEST_CONFIG['model_name'],
        max_seq_length=TEST_CONFIG['max_seq_length']
    )

    # Add pooling layer
    pooling_model = models.Pooling(
        word_embedding_model.get_word_embedding_dimension()
    )

    # Create the sentence transformer model
    model = SentenceTransformer(
        modules=[word_embedding_model, pooling_model]
    )

    return model

def test_fine_tune_model():
    """Test fine-tuning function with small dataset"""

    # Create output directory
    os.makedirs(TEST_CONFIG['output_dir'], exist_ok=True)

    # Step 1: Create training data
    logger.info("Step 1: Creating training data...")
    dataset = create_training_data()

    if len(dataset) == 0:
        logger.error("No training data available!")
        return

    # Step 2: Prepare negative samples
    logger.info("Step 2: Preparing negative samples...")
    training_dataset = prepare_negative_samples(dataset)

    if len(training_dataset) == 0:
        logger.error("No training examples with negatives!")
        return

    # Step 3: Setup model
    logger.info("Step 3: Setting up model...")
    model = setup_model()

    # Step 4: Setup training arguments
    logger.info("Step 4: Setting up training arguments...")
    train_args = SentenceTransformerTrainingArguments(
        output_dir=TEST_CONFIG['output_dir'],
        num_train_epochs=TEST_CONFIG['epochs'],
        per_device_train_batch_size=TEST_CONFIG['batch_size'],
        warmup_steps=TEST_CONFIG['warmup_steps'],
        learning_rate=TEST_CONFIG['learning_rate'],
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
    )

    # Step 5: Define loss function
    logger.info("Step 5: Setting up loss function...")
    train_loss = losses.MultipleNegativesRankingLoss(model)

    # Step 6: Setup trainer
    logger.info("Step 6: Setting up trainer...")
    trainer = SentenceTransformerTrainer(
        model=model,
        args=train_args,
        train_dataset=training_dataset,
        loss=train_loss,
    )

    # Step 7: Start training
    logger.info("Step 7: Starting training...")
    trainer.train()

    # Step 8: Save final model
    logger.info("Step 8: Saving final model...")
    model.save(TEST_CONFIG['output_dir'])

    # Save training configuration
    with open(os.path.join(TEST_CONFIG['output_dir'], 'test_training_config.json'), 'w') as f:
        json.dump(TEST_CONFIG, f, indent=2)

    logger.info(f"Test fine-tuning completed! Model saved to: {TEST_CONFIG['output_dir']}")

def test_model_loading():
    """Test that we can load the fine-tuned model"""

    try:
        logger.info("Testing model loading...")
        model = SentenceTransformer(TEST_CONFIG['output_dir'])

        # Test encoding
        test_sentences = ["Hello world", "This is a test"]
        embeddings = model.encode(test_sentences)

        logger.info(f"Model loaded successfully! Embedding shape: {embeddings.shape}")
        return True

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

if __name__ == "__main__":
    logger.info("Starting test fine-tuning of XLM-RoBERTa on WebFAQ dataset...")

    try:
        # Test fine-tuning with small dataset
        test_fine_tune_model()

        # Test model loading
        if test_model_loading():
            logger.info("Test pipeline completed successfully!")
        else:
            logger.error("Model loading test failed!")

    except Exception as e:
        logger.error(f"Test pipeline failed: {e}")
        import traceback
        traceback.print_exc()