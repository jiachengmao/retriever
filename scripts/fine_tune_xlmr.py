#!/usr/bin/env python3
"""
Fine-tune XLM-RoBERTa model on Question-Answer pairs from WebFAQ dataset
Simplified version for data with direct anchor/positive columns
"""

import logging
import os
import json
from datasets import load_from_disk, Dataset
from sentence_transformers import SentenceTransformer, losses, models
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
import torch
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simplified Configuration
CONFIG = {
    'model_name': 'PaDaS-Lab/xlm-roberta-base-msmarco',
    'local_model_path': 'models/xlm-roberta-base-msmarco',
    'local_data_path': 'web_faq_processed/multilingual_web_faq_10_samples',
    'output_dir': 'models/fine_tuned_xlm_roberta',
    'epochs': 3,
    'learning_rate': 2e-5,
    'max_seq_length': 128,
    'batch_size': 64,
    'gradient_accumulation_steps': 1,
    'warmup_ratio': 0.1,
}

def load_and_validate_dataset() -> Dataset:
    """Load dataset and validate column structure"""
    logger.info("Loading and validating dataset...")
    
    dataset_path = CONFIG['local_data_path']
    dataset = load_from_disk(dataset_path)
    
    logger.info(f"Loaded dataset with {len(dataset)} examples")
    logger.info(f"Dataset columns: {dataset.column_names}")
    
    # Validate required columns
    required_columns = {'anchor', 'positive'}
    available_columns = set(dataset.column_names)
    
    if not required_columns.issubset(available_columns):
        missing = required_columns - available_columns
        raise ValueError(f"Missing required columns: {missing}. Available: {available_columns}")
    
    # Remove any extra columns (keep only anchor and positive)
    extra_columns = available_columns - required_columns
    if extra_columns:
        logger.info(f"Removing extra columns: {extra_columns}")
        dataset = dataset.remove_columns(list(extra_columns))
    
    # Validate data quality
    if len(dataset) == 0:
        raise ValueError("Dataset is empty")
    
    # Check for empty strings
    empty_anchors = sum(1 for anchor in dataset['anchor'] if not anchor.strip())
    empty_positives = sum(1 for positive in dataset['positive'] if not positive.strip())
    
    if empty_anchors > 0 or empty_positives > 0:
        logger.warning(f"Found {empty_anchors} empty anchors and {empty_positives} empty positives")
        # Optionally filter out empty texts
        dataset = dataset.filter(lambda example: example['anchor'].strip() and example['positive'].strip())
        logger.info(f"After filtering: {len(dataset)} examples")
    
    logger.info(f"Final dataset size: {len(dataset)}")
    logger.info("Sample data:")
    for i in range(min(2, len(dataset))):
        sample = dataset[i]
        logger.info(f"  Example {i}:")
        logger.info(f"    Anchor: {sample['anchor'][:80]}...")
        logger.info(f"    Positive: {sample['positive'][:80]}...")
    
    return dataset

def setup_model() -> SentenceTransformer:
    """Setup the SentenceTransformer model"""
    # Try local path first, then HuggingFace
    if CONFIG.get('local_model_path') and os.path.exists(CONFIG['local_model_path']):
        logger.info(f"Loading model from local path: {CONFIG['local_model_path']}")
        model = SentenceTransformer(CONFIG['local_model_path'])
    else:
        logger.info(f"Loading model from HuggingFace: {CONFIG['model_name']}")
        word_embedding_model = models.Transformer(
            CONFIG['model_name'],
            max_seq_length=CONFIG['max_seq_length']
        )
        pooling_model = models.Pooling(
            word_embedding_model.get_word_embedding_dimension()
        )
        model = SentenceTransformer(
            modules=[word_embedding_model, pooling_model]
        )
    
    return model

def fine_tune_model(dataset: Dataset):
    """Fine-tune the model using SentenceTransformerTrainer"""
    logger.info("Starting fine-tuning...")
    
    # Setup model
    model = setup_model()
    
    # Use MultipleNegativesRankingLoss (ideal for QA pairs)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    
    # Training arguments
    training_args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(CONFIG['output_dir'], "checkpoints"),
        num_train_epochs=CONFIG['epochs'],
        per_device_train_batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate'],
        warmup_ratio=CONFIG['warmup_ratio'],
        logging_steps=100,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
        fp16=True,
        dataloader_pin_memory=False,
        remove_unused_columns=True,  # Let trainer handle column filtering
    )
    
    # Create trainer
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=train_loss,
    )
    
    # Log training info
    logger.info("Training Configuration:")
    logger.info(f"  Model: {CONFIG['model_name']}")
    logger.info(f"  Batch size: {CONFIG['batch_size']}")
    logger.info(f"  Gradient accumulation: {CONFIG['gradient_accumulation_steps']}")
    logger.info(f"  Effective batch size: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
    logger.info(f"  Training examples: {len(dataset)}")
    logger.info(f"  Epochs: {CONFIG['epochs']}")
    logger.info(f"  Learning rate: {CONFIG['learning_rate']}")
    
    # Start training
    trainer.train()
    
    # Save final model
    logger.info("Training complete. Saving final model...")
    model.save(CONFIG['output_dir'])
    
    # Save training config
    with open(os.path.join(CONFIG['output_dir'], 'training_config.json'), 'w') as f:
        json.dump(CONFIG, f, indent=2)
    
    logger.info(f"Model saved to: {CONFIG['output_dir']}")

def quick_evaluation(model_path: str, dataset: Dataset, sample_size: int = 100):
    """Quick evaluation on a sample of the data"""
    logger.info(f"Running quick evaluation on {sample_size} samples...")
    
    try:
        model = SentenceTransformer(model_path)
        
        # Sample data for evaluation
        if len(dataset) > sample_size:
            eval_dataset = dataset.select(range(sample_size))
        else:
            eval_dataset = dataset
        
        anchors = eval_dataset['anchor']
        positives = eval_dataset['positive']
        
        # Encode
        anchor_embeddings = model.encode(anchors)
        positive_embeddings = model.encode(positives)
        
        # Calculate similarities
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(anchor_embeddings, positive_embeddings)
        
        # Metrics
        diagonal_similarities = np.diag(similarities)
        avg_positive_similarity = np.mean(diagonal_similarities)
        
        # Off-diagonal similarities (approximate negative pairs)
        mask = ~np.eye(len(similarities), dtype=bool)
        off_diagonal_avg = np.mean(similarities[mask])
        
        logger.info("Quick Evaluation Results:")
        logger.info(f"  Average positive pair similarity: {avg_positive_similarity:.4f}")
        logger.info(f"  Average negative pair similarity: {off_diagonal_avg:.4f}")
        logger.info(f"  Similarity gap: {avg_positive_similarity - off_diagonal_avg:.4f}")
        
        return {
            "avg_positive_similarity": float(avg_positive_similarity),
            "avg_negative_similarity": float(off_diagonal_avg),
            "similarity_gap": float(avg_positive_similarity - off_diagonal_avg)
        }
        
    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        return {}

def main():
    """Main training pipeline"""
    logger.info("Starting XLM-R fine-tuning...")
    
    # GPU info
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        logger.warning("No GPU detected - training will be slow!")
    
    try:
        # Load and validate data
        dataset = load_and_validate_dataset()
        
        # Fine-tune model
        fine_tune_model(dataset)
        
        # Quick evaluation
        eval_results = quick_evaluation(CONFIG['output_dir'], dataset)
        logger.info(f"Final evaluation: {eval_results}")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()