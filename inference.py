"""
Inference Script for RNN Resume Classification
"""

import os
import argparse
import yaml
import pickle
from pathlib import Path

import torch
import torch.nn as nn

from src.data.preprocessing import ResumePreprocessor
from src.models.rnn_classifier import RNNClassifier
from src.training import get_device, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Inference with RNN Resume Classifier'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='models/best_model.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--vocab',
        type=str,
        default=None,
        help='Path to vocabulary file (overrides config)'
    )
    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Resume text for prediction'
    )
    parser.add_argument(
        '--file',
        type=str,
        default=None,
        help='Path to text file with resume'
    )
    batch_size = 32
    parser.add_argument(
        '--batch_file',
        type=str,
        default=None,
        help='Path to text file with multiple resumes (one per line)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=5,
        help='Number of top predictions to show'
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main inference function."""
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    
    # Get device
    device = get_device(config['training'].get('device', 'auto'))
    print(f"Using device: {device}")
    
    # Load vocabulary
    vocab_path = args.vocab or config['data'].get('vocab_path', 'data/vocab.pkl')
    if os.path.exists(vocab_path):
        with open(vocab_path, 'rb') as f:
            vocab_data = pickle.load(f)
        
        # Create preprocessor with loaded vocabulary
        preprocessor = ResumePreprocessor()
        preprocessor.word_to_idx = vocab_data['word_to_idx']
        preprocessor.idx_to_word = vocab_data['idx_to_word']
        preprocessor.label_to_idx = vocab_data['label_to_idx']
        preprocessor.idx_to_label = vocab_data['idx_to_label']
        preprocessor.vocab_size = vocab_data['vocab_size']
        
        print(f"Loaded vocabulary with {preprocessor.vocab_size} words")
        print(f"Number of classes: {len(preprocessor.label_to_idx)}")
        print(f"Categories: {list(preprocessor.label_to_idx.keys())}")
    else:
        print(f"Vocabulary file not found: {vocab_path}")
        return
    
    # Create model
    model_config = config['model']
    model = RNNClassifier(
        vocab_size=preprocessor.vocab_size,
        embed_dim=model_config.get('embed_dim', 128),
        hidden_dim=model_config.get('hidden_dim', 256),
        num_classes=len(preprocessor.label_to_idx),
        num_layers=model_config.get('num_layers', 2),
        rnn_type=model_config.get('rnn_type', 'lstm'),
        dropout=model_config.get('dropout', 0.3),
        bidirectional=model_config.get('bidirectional', True),
        use_attention=model_config.get('use_attention', True),
        attention_dim=model_config.get('attention_dim', 128)
    )
    
    # Load checkpoint
    checkpoint_path = args.checkpoint
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
        
        if 'epoch' in checkpoint:
            print(f"Checkpoint epoch: {checkpoint['epoch']}")
    else:
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    # Move model to device
    model = model.to(device)
    model.eval()
    
    print("\n" + "="*60)
    print("RNN RESUME CLASSIFIER - INFERENCE MODE")
    print("="*60)
    
    # Prepare text input
    if args.text:
        texts = [args.text]
    elif args.file:
        with open(args.file, 'r', encoding='utf-8', errors='ignore') as f:
            texts = [f.read()]
    elif args.batch_file:
        with open(args.batch_file, 'r', encoding='utf-8', errors='ignore') as f:
            texts = [line.strip() for line in f if line.strip()]
    else:
        # Interactive mode
        print("\nEnter resume text (press Ctrl+D or Ctrl+Z on new line to submit):")
        try:
            import sys
            text_input = sys.stdin.read()
            texts = [text_input]
        except KeyboardInterrupt:
            return
    
    print(f"\nProcessing {len(texts)} resume(s)...")
    
    # Make predictions
    for i, text in enumerate(texts):
        print(f"\n{'-'*60}")
        print(f"Resume {i+1}:")
        print(f"{'-'*60}")
        
        # Preprocess text
        encoded = preprocessor.encode_text(text)
        tokens = preprocessor.tokenize(text)[:preprocessor.max_seq_len]
        
        print(f"Tokens: {len(tokens)} words")
        
        # Convert to tensor
        text_tensor = torch.tensor([encoded], dtype=torch.long).to(device)
        
        # Get prediction
        with torch.no_grad():
            logits, attention_weights = model(text_tensor)
            probs = torch.softmax(logits, dim=-1)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs[0], k=args.top_k)
        
        print(f"\nPredictions (top {args.top_k}):")
        print("-"*40)
        for j in range(len(top_probs)):
            idx = top_indices[j].item()
            label = preprocessor.idx_to_label[idx]
            confidence = top_probs[j].item()
            bar = "█" * int(confidence * 20)
            print(f"{j+1}. {label:<25} {confidence:.4f} {bar}")
        
        # Show top prediction
        top_idx = top_indices[0].item()
        top_label = preprocessor.idx_to_label[top_idx]
        top_confidence = top_probs[0].item()
        
        print(f"\n>>> TOP PREDICTION: {top_label} (confidence: {top_confidence:.2%})")
        
        # Show attention if available
        if attention_weights is not None:
            attn = attention_weights[0].cpu().numpy()
            token_attn = list(zip(tokens, attn[:len(tokens)]))
            token_attn.sort(key=lambda x: -x[1])
            
            print(f"\nTop attention tokens:")
            for token, weight in token_attn[:10]:
                if len(token) > 2:  # Skip very short tokens
                    print(f"  {token}: {weight:.4f}")
    
    print("\n" + "="*60)
    print("Inference completed!")
    print("="*60)


if __name__ == "__main__":
    main()
