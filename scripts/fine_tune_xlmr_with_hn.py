#!/usr/bin/env python3
"""
Fine-tune XLM-RoBERTa model on Question-Answer pairs with Hard Negatives
Uses triplet loss with mined hard negatives for improved performance
"""

import logging
import os
import json
from datasets import load_from_disk, Dataset
from sentence_transformers import SentenceTransformer, losses, models
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.evaluation import TripletEvaluator
import torch
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration for training with Hard Negatives
CONFIG = {
    'model_name': 'PaDaS-Lab/xlm-roberta-base-msmarco',
    'local_model_path': 'models/xlm-roberta-base-msmarco',
    'local_data_path': 'web_faq_processed/multilingual_web_faq_with_hn',
    'output_dir': 'models/fine_tuned_xlm_roberta_hn',
    'epochs': 3,
    'learning_rate': 2e-5,
    'max_seq_length': 128,
    'batch_size': 32, 
    'gradient_accumulation_steps': 1,
    'warmup_ratio': 0.1,
    'gradient_clip': 1.0,
    'triplet_margin': 1.0,  # Margin for triplet loss
}

def load_and_validate_dataset() -> Dataset:
    """Load dataset and validate column structure for triplet training"""
    logger.info("Loading and validating dataset with hard negatives...")
    
    dataset_path = CONFIG['local_data_path']
    dataset = load_from_disk(dataset_path)
    
    logger.info(f"Loaded dataset with {len(dataset)} examples")
    logger.info(f"Dataset columns: {dataset.column_names}")
    
    # Validate required columns for triplet training
    required_columns = {'anchor', 'positive', 'hard_negative'}
    available_columns = set(dataset.column_names)
    
    if not required_columns.issubset(available_columns):
        missing = required_columns - available_columns
        raise ValueError(f"Missing required columns: {missing}. Available: {available_columns}")
    
    # Remove any extra columns (keep only anchor, positive, hard_negative)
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
    empty_negatives = sum(1 for negative in dataset['hard_negative'] if not negative.strip())
    
    if empty_anchors > 0 or empty_positives > 0 or empty_negatives > 0:
        logger.warning(f"Found {empty_anchors} empty anchors, {empty_positives} empty positives, {empty_negatives} empty negatives")
        # Filter out empty texts
        dataset = dataset.filter(lambda example: 
            example['anchor'].strip() and 
            example['positive'].strip() and 
            example['hard_negative'].strip()
        )
        logger.info(f"After filtering: {len(dataset)} examples")
    
    logger.info(f"Final dataset size: {len(dataset)} triplets")
    logger.info("Sample triplets:")
    for i in range(min(2, len(dataset))):
        sample = dataset[i]
        logger.info(f"  Example {i}:")
        logger.info(f"    Anchor: {sample['anchor'][:60]}...")
        logger.info(f"    Positive: {sample['positive'][:60]}...")
        logger.info(f"    Hard Negative: {sample['hard_negative'][:60]}...")
    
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
            word_embedding_model.get_word_embedding_dimension(),
            pooling_mode='mean'
        )
        model = SentenceTransformer(
            modules=[word_embedding_model, pooling_model]
        )
    
    return model

def prepare_triplet_data(dataset: Dataset):
    """
    Prepare data for triplet loss training
    Returns a dataset with separate columns for each triplet component
    """
    logger.info("Preparing triplet data for training...")
    
    # For triplet loss, we need to keep the columns separate
    # The trainer will handle the batching correctly
    return dataset

def fine_tune_model_with_hn(dataset: Dataset):
    """Fine-tune the model using triplet loss with hard negatives"""
    logger.info("Starting fine-tuning with Hard Negatives...")
    
    # Setup model
    model = setup_model()
    
    # Prepare data - keep columns separate for triplet loss
    triplet_dataset = prepare_triplet_data(dataset)
    
    # Use Triplet Loss with Hard Negatives
    train_loss = losses.TripletLoss(
        model=model,
        distance_metric=losses.TripletDistanceMetric.COSINE,
        triplet_margin=CONFIG['triplet_margin']
    )
    
    # Training arguments
    training_args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(CONFIG['output_dir'], "checkpoints"),
        num_train_epochs=CONFIG['epochs'],
        per_device_train_batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate'],
        warmup_ratio=CONFIG['warmup_ratio'],
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
        fp16=False,  # Keep disabled for MPS stability
        dataloader_pin_memory=False,
        remove_unused_columns=False,  # Important: Keep all columns for triplet loss
        max_grad_norm=CONFIG['gradient_clip'],
    )
    
    # Create trainer with data columns specified
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=triplet_dataset,
        loss=train_loss,
    )
    
    # Log training info
    logger.info("Training Configuration with Hard Negatives:")
    logger.info(f"  Model: {CONFIG['model_name']}")
    logger.info(f"  Batch size: {CONFIG['batch_size']}")
    logger.info(f"  Gradient accumulation: {CONFIG['gradient_accumulation_steps']}")
    logger.info(f"  Effective batch size: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
    logger.info(f"  Training triplets: {len(triplet_dataset)}")
    logger.info(f"  Epochs: {CONFIG['epochs']}")
    logger.info(f"  Learning rate: {CONFIG['learning_rate']}")
    logger.info(f"  Triplet margin: {CONFIG['triplet_margin']}")
    logger.info(f"  Loss function: TripletLoss with cosine distance")
    
    # Start training
    trainer.train()
    
    # Save final model
    logger.info("Training complete. Saving final model...")
    model.save(CONFIG['output_dir'])
    
    # Save training config
    with open(os.path.join(CONFIG['output_dir'], 'training_config.json'), 'w') as f:
        json.dump(CONFIG, f, indent=2)
    
    logger.info(f"Model saved to: {CONFIG['output_dir']}")
    
    return model

def fine_tune_model_with_mnr(dataset: Dataset):
    """Alternative: Use MultipleNegativesRankingLoss which is more stable"""
    logger.info("Starting fine-tuning with MultipleNegativesRankingLoss...")
    
    # Setup model
    model = setup_model()
    
    # Prepare data for MNR loss
    def prepare_mnr_data(dataset):
        """Prepare data for MultipleNegativesRankingLoss"""
        mnr_dataset = dataset.map(lambda example: {
            'anchor': example['anchor'],
            'positive': example['positive'],
            'negative': example['hard_negative']
        })
        return mnr_dataset
    
    mnr_dataset = prepare_mnr_data(dataset)
    
    # Use MultipleNegativesRankingLoss as alternative
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    
    # Training arguments
    training_args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(CONFIG['output_dir'], "checkpoints"),
        num_train_epochs=CONFIG['epochs'],
        per_device_train_batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate'],
        warmup_ratio=CONFIG['warmup_ratio'],
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
        fp16=False,
        dataloader_pin_memory=False,
        remove_unused_columns=True,
        max_grad_norm=CONFIG['gradient_clip'],
    )
    
    # Create trainer
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=mnr_dataset,
        loss=train_loss,
    )
    
    logger.info("Using MultipleNegativesRankingLoss as alternative...")
    trainer.train()
    
    # Save model
    model.save(CONFIG['output_dir'])
    logger.info(f"Model saved to: {CONFIG['output_dir']}")
    
    return model

def evaluate_triplet_model(model_path: str, dataset: Dataset, sample_size: int = 100):
    """Comprehensive evaluation of the triplet model"""
    logger.info(f"Running comprehensive evaluation on {sample_size} samples...")
    
    try:
        model = SentenceTransformer(model_path)
        
        # Sample data for evaluation
        if len(dataset) > sample_size:
            eval_dataset = dataset.select(range(sample_size))
        else:
            eval_dataset = dataset
        
        anchors = eval_dataset['anchor']
        positives = eval_dataset['positive']
        negatives = eval_dataset['hard_negative']
        
        # Encode all texts
        logger.info("Encoding anchors, positives, and negatives...")
        anchor_embeddings = model.encode(anchors, normalize_embeddings=True, show_progress_bar=True)
        positive_embeddings = model.encode(positives, normalize_embeddings=True, show_progress_bar=True)
        negative_embeddings = model.encode(negatives, normalize_embeddings=True, show_progress_bar=True)
        
        # Calculate similarities
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Positive similarities (anchor vs positive)
        pos_similarities = []
        for i in range(len(anchor_embeddings)):
            sim = cosine_similarity([anchor_embeddings[i]], [positive_embeddings[i]])[0][0]
            pos_similarities.append(sim)
        
        # Negative similarities (anchor vs hard negative)
        neg_similarities = []
        for i in range(len(anchor_embeddings)):
            sim = cosine_similarity([anchor_embeddings[i]], [negative_embeddings[i]])[0][0]
            neg_similarities.append(sim)
        
        # Cross similarities (anchor vs other positives/negatives)
        cross_pos_similarities = cosine_similarity(anchor_embeddings, positive_embeddings)
        cross_neg_similarities = cosine_similarity(anchor_embeddings, negative_embeddings)
        
        # Remove diagonal for cross similarities
        mask = ~np.eye(len(cross_pos_similarities), dtype=bool)
        cross_pos_avg = np.mean(cross_pos_similarities[mask])
        cross_neg_avg = np.mean(cross_neg_similarities[mask])
        
        # Calculate metrics
        avg_positive_similarity = np.mean(pos_similarities)
        avg_negative_similarity = np.mean(neg_similarities)
        similarity_gap = avg_positive_similarity - avg_negative_similarity
        
        # Triplet success rate (positive > negative by margin)
        margin = CONFIG['triplet_margin']
        triplet_successes = sum(1 for i in range(len(pos_similarities)) 
                              if pos_similarities[i] > neg_similarities[i] + margin)
        triplet_success_rate = triplet_successes / len(pos_similarities)
        
        logger.info("Triplet Model Evaluation Results:")
        logger.info(f"  Average positive similarity: {avg_positive_similarity:.4f}")
        logger.info(f"  Average negative similarity: {avg_negative_similarity:.4f}")
        logger.info(f"  Similarity gap: {similarity_gap:.4f}")
        logger.info(f"  Triplet success rate (margin={margin}): {triplet_success_rate:.2%}")
        logger.info(f"  Cross positive similarity: {cross_pos_avg:.4f}")
        logger.info(f"  Cross negative similarity: {cross_neg_avg:.4f}")
        
        # Show some examples
        logger.info("Sample Predictions:")
        for i in range(min(3, len(eval_dataset))):
            logger.info(f"  Example {i+1}:")
            logger.info(f"    Anchor: {anchors[i][:50]}...")
            logger.info(f"    Positive similarity: {pos_similarities[i]:.4f}")
            logger.info(f"    Negative similarity: {neg_similarities[i]:.4f}")
            logger.info(f"    Difference: {pos_similarities[i] - neg_similarities[i]:.4f}")
        
        return {
            "avg_positive_similarity": float(avg_positive_similarity),
            "avg_negative_similarity": float(avg_negative_similarity),
            "similarity_gap": float(similarity_gap),
            "triplet_success_rate": float(triplet_success_rate),
            "cross_positive_similarity": float(cross_pos_avg),
            "cross_negative_similarity": float(cross_neg_avg)
        }
        
    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {}

def compare_with_original_model(hn_model_path: str, original_model_path: str, dataset: Dataset):
    """Compare the HN-trained model with original model"""
    logger.info("Comparing HN-trained model with original model...")
    
    try:
        hn_model = SentenceTransformer(hn_model_path)
        original_model = SentenceTransformer(original_model_path)
        
        # Use smaller sample for comparison
        sample_size = min(50, len(dataset))
        eval_dataset = dataset.select(range(sample_size))
        
        anchors = eval_dataset['anchor']
        positives = eval_dataset['positive']
        negatives = eval_dataset['hard_negative']
        
        # Encode with both models
        hn_anchor_emb = hn_model.encode(anchors, normalize_embeddings=True)
        hn_pos_emb = hn_model.encode(positives, normalize_embeddings=True)
        hn_neg_emb = hn_model.encode(negatives, normalize_embeddings=True)
        
        orig_anchor_emb = original_model.encode(anchors, normalize_embeddings=True)
        orig_pos_emb = original_model.encode(positives, normalize_embeddings=True)
        orig_neg_emb = original_model.encode(negatives, normalize_embeddings=True)
        
        # Calculate similarities
        from sklearn.metrics.pairwise import cosine_similarity
        
        def calculate_metrics(anchor_emb, pos_emb, neg_emb):
            pos_sims = [cosine_similarity([a], [p])[0][0] for a, p in zip(anchor_emb, pos_emb)]
            neg_sims = [cosine_similarity([a], [n])[0][0] for a, n in zip(anchor_emb, neg_emb)]
            gap = np.mean(pos_sims) - np.mean(neg_sims)
            return np.mean(pos_sims), np.mean(neg_sims), gap
        
        hn_pos, hn_neg, hn_gap = calculate_metrics(hn_anchor_emb, hn_pos_emb, hn_neg_emb)
        orig_pos, orig_neg, orig_gap = calculate_metrics(orig_anchor_emb, orig_pos_emb, orig_neg_emb)
        
        logger.info("Model Comparison Results:")
        logger.info(f"  {'Metric':<25} {'Original':<10} {'HN-Trained':<10} {'Improvement':<10}")
        logger.info(f"  {'Positive Similarity':<25} {orig_pos:.4f}     {hn_pos:.4f}     {hn_pos-orig_pos:+.4f}")
        logger.info(f"  {'Negative Similarity':<25} {orig_neg:.4f}     {hn_neg:.4f}     {hn_neg-orig_neg:+.4f}")
        logger.info(f"  {'Similarity Gap':<25} {orig_gap:.4f}     {hn_gap:.4f}     {hn_gap-orig_gap:+.4f}")
        
        return {
            'hn_model': {'positive': hn_pos, 'negative': hn_neg, 'gap': hn_gap},
            'original_model': {'positive': orig_pos, 'negative': orig_neg, 'gap': orig_gap},
            'improvement': {'positive': hn_pos-orig_pos, 'negative': hn_neg-orig_neg, 'gap': hn_gap-orig_gap}
        }
        
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        return {}

def main():
    """Main training pipeline with Hard Negatives"""
    logger.info("Starting XLM-R fine-tuning with Hard Negatives...")
    
    # GPU info
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    elif hasattr(torch, 'mps') and torch.mps.is_available():
        logger.info("Using Apple Silicon MPS")
    else:
        logger.warning("No GPU detected - training will be slow!")
    
    try:
        # Load and validate data with hard negatives
        dataset = load_and_validate_dataset()
        
        # Try the main approach first
        # try:
        #     model = fine_tune_model_with_hn(dataset)
        # except Exception as e:
        #     logger.warning(f"TripletLoss failed: {e}")
        #     logger.info("Falling back to MultipleNegativesRankingLoss...")
        #     model = fine_tune_model_with_mnr(dataset)

        model = fine_tune_model_with_hn(dataset)
        
        # Comprehensive evaluation
        eval_results = evaluate_triplet_model(CONFIG['output_dir'], dataset)
        logger.info(f"Final evaluation: {eval_results}")
        
        # Compare with original model if available
        original_model_path = 'models/fine_tuned_xlm_roberta_20251106_122707'
        if os.path.exists(original_model_path):
            comparison_results = compare_with_original_model(
                CONFIG['output_dir'], 
                original_model_path, 
                dataset
            )
            logger.info(f"Model comparison: {comparison_results}")
        
        logger.info("Training with Hard Negatives completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()