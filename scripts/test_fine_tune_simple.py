#!/usr/bin/env python3
"""
Simple test fine-tuning script for quick verification

This script uses a very small subset of data to test the fine-tuning pipeline
"""

import torch
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader
from datasets import load_dataset
import logging
import json
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_minimal_training_data():
    """Prepare minimal training data for quick testing"""

    logger.info("Preparing minimal training data...")

    train_examples = []

    # Use only Uzbek for quick testing
    lang = 'uzb'

    try:
        # Load corpus, queries, and qrels
        corpus = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-corpus")
        queries = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-queries")
        qrels = load_dataset("PaDaS-Lab/webfaq-retrieval", f"{lang}-qrels")

        # Get train split data
        train_queries = queries.get('train', [])
        train_corpus = corpus.get('corpus', [])
        train_qrels = qrels.get('train', [])

        if not train_queries or not train_corpus or not train_qrels:
            logger.warning(f"No training data found for language {lang}")
            return []

        # Create mapping for quick lookup
        query_map = {q['_id']: q['text'] for q in train_queries}
        corpus_map = {c['_id']: c['text'] for c in train_corpus}

        # Extract first 50 QA pairs
        qa_pairs = []
        count = 0
        for qrel in train_qrels:
            if count >= 50:
                break

            query_id = qrel['query-id']
            doc_id = qrel['corpus-id']

            if query_id in query_map and doc_id in corpus_map:
                qa_pairs.append({
                    'query': query_map[query_id],
                    'answer': corpus_map[doc_id],
                    'language': lang
                })
                count += 1

        # Convert to InputExamples
        for pair in qa_pairs:
            train_examples.append(InputExample(
                texts=[pair['query'], pair['answer']],
                label=1.0
            ))

        logger.info(f"Prepared {len(train_examples)} training examples from {lang}")

    except Exception as e:
        logger.error(f"Error preparing training data: {e}")

    return train_examples

def test_fine_tune():
    """Test fine-tuning with minimal data"""

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"models/test_finetuned_{timestamp}"
    os.makedirs(output_path, exist_ok=True)

    logger.info("Starting test fine-tuning...")

    # Prepare data
    train_examples = prepare_minimal_training_data()

    if len(train_examples) == 0:
        logger.error("No training data available!")
        return None, output_path

    # Create model
    logger.info("Creating model...")
    model = SentenceTransformer("PaDaS-Lab/xlm-roberta-base-msmarco")

    # Create data loader
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=4  # Very small batch size for testing
    )

    # Define loss function
    train_loss = losses.MultipleNegativesRankingLoss(model)

    # Simple training configuration
    num_epochs = 1  # Just 1 epoch for testing
    warmup_steps = 10

    logger.info("Starting training...")
    logger.info(f"Training for {num_epochs} epoch")
    logger.info("Batch size: 4")
    logger.info(f"Training examples: {len(train_examples)}")

    # Fine-tune the model
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        output_path=output_path,
        show_progress_bar=True
    )

    logger.info(f"Test fine-tuning completed! Model saved to {output_path}")

    # Save training configuration
    config = {
        'model_name': 'PaDaS-Lab/xlm-roberta-base-msmarco',
        'dataset': 'WebFAQ (Uzbek subset)',
        'training_examples': len(train_examples),
        'epochs': num_epochs,
        'batch_size': 4,
        'output_path': output_path,
        'timestamp': timestamp
    }

    with open(os.path.join(output_path, 'test_training_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    return model, output_path

def test_model_functionality(model_path):
    """Test that the fine-tuned model works correctly"""

    try:
        logger.info(f"Testing model from {model_path}")

        # Load the fine-tuned model
        model = SentenceTransformer(model_path)

        # Test encoding
        test_sentences = [
            "How do I reset my password?",
            "What are the system requirements?",
            "How to contact customer support?"
        ]

        embeddings = model.encode(test_sentences)

        logger.info("Model loaded successfully!")
        logger.info(f"Embedding shape: {embeddings.shape}")
        logger.info(f"Number of sentences: {len(test_sentences)}")

        # Test similarity
        query = "How to reset password"
        query_embedding = model.encode([query])

        similarities = torch.nn.functional.cosine_similarity(
            torch.tensor(query_embedding),
            torch.tensor(embeddings)
        )

        logger.info("Similarity scores:")
        for i, (sentence, similarity) in enumerate(zip(test_sentences, similarities)):
            logger.info(f"  '{sentence}': {similarity:.4f}")

        return True

    except Exception as e:
        logger.error(f"Error testing model: {e}")
        return False

if __name__ == "__main__":
    logger.info("Starting simple test fine-tuning...")

    try:
        # Test fine-tuning
        model, output_path = test_fine_tune()

        if model is not None:
            # Test model functionality
            if test_model_functionality(output_path):
                logger.info("\n=== Test Fine-tuning Successful! ===")
                logger.info(f"Model saved to: {output_path}")
                logger.info("The fine-tuning pipeline is working correctly.")
            else:
                logger.error("Model functionality test failed!")
        else:
            logger.error("Fine-tuning failed!")

    except Exception as e:
        logger.error(f"Test pipeline failed: {e}")
        import traceback
        traceback.print_exc()