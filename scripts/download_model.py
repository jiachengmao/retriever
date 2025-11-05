#!/usr/bin/env python3
"""Script to download and test the XLM-RoBERTa model"""
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_xlmr_model():
    """Download and test XLM-RoBERTa model"""

    # Using the XLM-RoBERTa base model
    model_name = "PaDaS-Lab/xlm-roberta-base-msmarco"

    logger.info(f"Downloading model: {model_name}")

    try:
        # Using sentence-transformers for easier embedding generation
        model = SentenceTransformer(model_name)
        model.save('./models/xlm-roberta-base-msmarco')

        # Test the model with some sample text
        test_sentences = [
            "Hello world!",
            "Bonjour le monde!",
            "Hola mundo!",
            "你好世界！"
        ]

        embeddings = model.encode(test_sentences)

        logger.info("Model downloaded successfully!")
        logger.info(f"Embedding shape: {embeddings.shape}")
        logger.info(f"Sample embeddings computed for {len(test_sentences)} sentences")

        # Save model info
        model_info = {
            "model_name": model_name,
            "embedding_dim": embeddings.shape[1],
            "max_seq_length": model.max_seq_length,
            "test_sentences": test_sentences
        }

        logger.info(f"Model info: {model_info}")

        return model, model_info

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        raise


if __name__ == "__main__":
    model, model_info = download_xlmr_model()
    print("\nModel successfully downloaded and tested!")
    print(f"Model: {model_info['model_name']}")
    print(f"Embedding dimension: {model_info['embedding_dim']}")
    print(f"Max sequence length: {model_info['max_seq_length']}")