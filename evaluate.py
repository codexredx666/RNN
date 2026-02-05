"""
Evaluation Script for RNN Resume Classification
"""

import os
import argparse
import yaml
import pickle
from pathlib import Path

import torch
import torch.nn as nn

from src.data.preprocessing import load_resume_data, ResumePreprocessor
from src.data.dataset import split_data, ResumeDataModule
from src.models.rnn_classifier import RNNClassifier
from src.evaluation import Evaluator
from src.training import get_device, load_checkpoint, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate RNN Resume Classifier'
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
        '--data_dir',
        type=str,
        default=None,
        help='Path to data directory (overrides config)'
    )
    parser.add_argument(
        '--vocab',
        type=str,
        default=None,
        help='Path to vocabulary file (overrides config)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size (overrides config)'
    )
    parser.add_argument(
        '--save_results',
        action='store_true',
        default=True,
        help='Save evaluation results'
    )
    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='Directory to save results'
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main evaluation function."""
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
        if 'history' in checkpoint:
            print(f"Training history available")
    else:
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    # Move model to device
    model = model.to(device)
    model.eval()
    
    # Load data
    data_dir = args.data_dir or config['data']['data_dir']
    print(f"Loading data from: {data_dir}")
    
    data = load_resume_data(data_dir)
    if not data:
        # Create sample data for demonstration
        print("No data found. Creating sample data...")
        data = [
            ("Experienced software engineer with Python, Java, and JavaScript skills. "
             "5 years of experience in full-stack development.", "Software Engineer"),
            ("Data scientist with expertise in machine learning and deep learning.", "Data Scientist"),
            ("Project manager with agile methodology experience.", "Project Manager"),
            ("Marketing manager with digital marketing expertise.", "Marketing Manager"),
            ("Financial analyst with strong quantitative skills.", "Financial Analyst"),
        ]
        print(f"Created {len(data)} sample resumes")
    else:
        print(f"Loaded {len(data)} resumes")
    
    # Process data
    print("Processing data...")
    texts, labels = zip(*data)
    encoded_texts, encoded_labels = preprocessor.process_dataset(list(texts), list(labels))
    
    # Split data
    print("Splitting data...")
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
        encoded_texts,
        encoded_labels,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_state=args.seed
    )
    
    print(f"Train: {len(train_texts)} samples")
    print(f"Validation: {len(val_texts)} samples")
    print(f"Test: {len(test_texts)} samples")
    
    # Create label names
    label_names = [preprocessor.idx_to_label[i] for i in range(len(preprocessor.idx_to_label))]
    
    # Create evaluator
    batch_size = args.batch_size or config['training'].get('batch_size', 32)
    
    # Create test dataset
    from torch.utils.data import TensorDataset, DataLoader
    
    test_dataset = TensorDataset(
        torch.tensor(test_texts, dtype=torch.long),
        torch.tensor(test_labels, dtype=torch.long)
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        label_names=label_names
    )
    
    # Get predictions
    print("\nEvaluating model...")
    predictions, probabilities, true_labels = evaluator.get_predictions()
    
    # Compute metrics
    print("\nComputing metrics...")
    metrics = evaluator.compute_metrics()
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (Macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (Macro): {metrics['recall_macro']:.4f}")
    print(f"F1 Score (Macro): {metrics['f1_macro']:.4f}")
    print(f"Precision (Weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (Weighted): {metrics['recall_weighted']:.4f}")
    print(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
    
    if 'roc_auc_ovr' in metrics:
        print(f"ROC-AUC (OvR): {metrics['roc_auc_ovr']:.4f}")
    
    # Classification report
    print("\n" + "-"*50)
    print("CLASSIFICATION REPORT")
    print("-"*50)
    report = evaluator.get_classification_report()
    print(report)
    
    # Confusion matrix
    print("\n" + "-"*50)
    print("CONFUSION MATRIX")
    print("-"*50)
    cm = evaluator.get_confusion_matrix()
    print(cm)
    
    # Save results
    if args.save_results:
        os.makedirs(args.results_dir, exist_ok=True)
        
        # Save metrics
        import json
        metrics_path = os.path.join(args.results_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")
        
        # Save classification report
        report_path = os.path.join(args.results_dir, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"Classification report saved to {report_path}")
        
        # Plot confusion matrix
        evaluator.plot_confusion_matrix(
            save_path=os.path.join(args.results_dir, 'confusion_matrix.png')
        )
        
        # Plot per-class metrics
        evaluator.plot_per_class_metrics(
            save_path=os.path.join(args.results_dir, 'per_class_metrics.png')
        )
    
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
