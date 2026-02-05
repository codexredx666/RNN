"""
Main Training Script for RNN Resume Classification
"""

import os
import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn

from src.data.preprocessing import load_resume_data, ResumePreprocessor
from src.data.dataset import split_data, ResumeDataModule
from src.models.rnn_classifier import RNNClassifier
from src.training import Trainer, set_seed, get_device


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train RNN Resume Classifier'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='Path to data directory (overrides config)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of training epochs (overrides config)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size (overrides config)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Learning rate (overrides config)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.data_dir:
        config['data']['data_dir'] = args.data_dir
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    # Set random seed
    set_seed(args.seed)
    
    # Get device
    device = get_device(config['training'].get('device', 'auto'))
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(config['data'].get('processed_dir', 'data/processed'), exist_ok=True)
    os.makedirs(config['output'].get('model_dir', 'models'), exist_ok=True)
    os.makedirs(config['output'].get('results_dir', 'results'), exist_ok=True)
    
    # Load data
    data_dir = config['data']['data_dir']
    print(f"Loading data from: {data_dir}")
    
    data = load_resume_data(data_dir)
    if not data:
        # Create sample data for demonstration
        print("No data found. Creating sample data...")
        data = [
            ("Experienced software engineer with Python, Java, and JavaScript skills. "
             "5 years of experience in full-stack development. Proficient in Django, React, "
             "PostgreSQL, and AWS cloud services. Led a team of 5 developers in building "
             "scalable web applications.", "Software Engineer"),
            ("Data scientist with expertise in machine learning, deep learning, and statistical "
             "analysis. Proficient in Python, TensorFlow, PyTorch, and SQL. Experience with "
             "NLP, computer vision, and predictive modeling. PhD in Computer Science.", "Data Scientist"),
            ("Project manager with 8 years of experience in IT project management. "
             "Certified PMP with expertise in Agile, Scrum, and Waterfall methodologies. "
             "Led cross-functional teams of up to 20 members. Strong communication and "
             "stakeholder management skills.", "Project Manager"),
            ("Marketing manager with digital marketing expertise. Proficient in SEO, SEM, "
             "social media marketing, and content strategy. Experience with Google Analytics, "
             "Facebook Ads, and email marketing platforms. MBA from top business school.", "Marketing Manager"),
            ("Financial analyst with strong quantitative skills. Proficient in financial modeling, "
             "valuation, and investment analysis. Experience with Excel, VBA, and Python. "
             "CFA charterholder with 3 years of experience in investment banking.", "Financial Analyst"),
            ("Human resources specialist with talent acquisition and employee relations expertise. "
             "Proficient in HRIS systems, recruiting, and performance management. SHRM-CP certified "
             "with experience in startup environments.", "Human Resources"),
            ("UX designer with user research and interface design skills. Proficient in Figma, "
             "Sketch, and Adobe XD. Experience with design systems and prototyping. "
             "Portfolio includes work for Fortune 500 companies.", "UX Designer"),
            ("DevOps engineer with cloud infrastructure and automation expertise. Proficient in AWS, "
             "Docker, Kubernetes, and Terraform. Experience with CI/CD pipelines and "
             "infrastructure as code. Strong scripting skills in Python and Bash.", "DevOps Engineer"),
            ("Sales representative with B2B sales experience. Proficient in CRM systems, "
             "negotiation, and client relationship management. Exceeded sales targets by 150% "
             "for 3 consecutive years. MBA with focus on sales management.", "Sales"),
            ("Operations manager with supply chain and logistics expertise. Proficient in "
             "inventory management, process optimization, and lean manufacturing. "
             "Experience with ERP systems and data-driven decision making.", "Operations Manager"),
        ]
        print(f"Created {len(data)} sample resumes")
    else:
        print(f"Loaded {len(data)} resumes")
    
    # Create preprocessor
    preprocessor = ResumePreprocessor(
        max_seq_len=config['data'].get('max_seq_len', 500),
        min_freq=config['data'].get('min_freq', 2)
    )
    
    # Process data
    print("Processing data...")
    texts, labels = zip(*data)
    encoded_texts, encoded_labels = preprocessor.process_dataset(list(texts), list(labels))
    
    print(f"Vocab size: {preprocessor.vocab_size}")
    print(f"Number of classes: {len(preprocessor.label_to_idx)}")
    
    # Save vocabulary
    vocab_path = config['data'].get('vocab_path', 'data/vocab.pkl')
    preprocessor.save_vocabulary(vocab_path)
    
    # Split data
    print("Splitting data...")
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
        encoded_texts,
        encoded_labels,
        train_ratio=config['data'].get('train_ratio', 0.7),
        val_ratio=config['data'].get('val_ratio', 0.15),
        test_ratio=config['data'].get('test_ratio', 0.15),
        random_state=args.seed
    )
    
    print(f"Train: {len(train_texts)} samples")
    print(f"Validation: {len(val_texts)} samples")
    print(f"Test: {len(test_texts)} samples")
    
    # Create data module
    data_module = ResumeDataModule(
        train_texts, train_labels,
        val_texts, val_labels,
        test_texts, test_labels,
        batch_size=config['training'].get('batch_size', 32)
    )
    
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
    
    # Print model info
    from src.training import count_parameters
    total, trainable = count_parameters(model)
    print(f"\nModel: {model_config.get('rnn_type', 'lstm').upper()}")
    print(f"Parameters: {total:,} total, {trainable:,} trainable")
    
    # Move model to device
    model = model.to(device)
    
    # Create optimizer and loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training'].get('learning_rate', 0.001),
        weight_decay=config['training'].get('weight_decay', 1e-5)
    )
    criterion = nn.CrossEntropyLoss()
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        from src.training import load_checkpoint
        start_epoch, metrics = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed training from epoch {start_epoch}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=data_module.train_dataloader(),
        val_loader=data_module.val_dataloader(),
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        config=config['training']
    )
    
    # Train
    history = trainer.train()
    
    # Save final model
    final_model_path = os.path.join(
        config['output'].get('model_dir', 'models'),
        'final_model.pt'
    )
    torch.save({
        'epoch': len(history['train_loss']),
        'model_state_dict': model.state_dict(),
        'history': history,
        'label_to_idx': preprocessor.label_to_idx,
        'idx_to_label': preprocessor.idx_to_label
    }, final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
