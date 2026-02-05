"""
Evaluation Module for Resume Classification
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns


class Evaluator:
    """Evaluation class for RNN Resume Classifier."""
    
    def __init__(self,
                 model: nn.Module,
                 test_loader: DataLoader,
                 device: torch.device,
                 label_names: Optional[List[str]] = None):
        """
        Initialize the evaluator.
        
        Args:
            model: PyTorch model
            test_loader: Test data loader
            device: Evaluation device
            label_names: List of class names
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.label_names = label_names
        
        self.predictions = None
        self.probabilities = None
        self.labels = None
        
    @torch.no_grad()
    def get_predictions(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get predictions from the model.
        
        Returns:
            Tuple of (predictions, probabilities, true labels)
        """
        self.model.eval()
        
        all_preds = []
        all_probs = []
        all_labels = []
        
        for texts, labels in self.test_loader:
            texts = texts.to(self.device)
            
            logits, _ = self.model(texts)
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())
            all_labels.append(labels)
        
        self.predictions = torch.cat(all_preds)
        self.probabilities = torch.cat(all_probs)
        self.labels = torch.cat(all_labels)
        
        return self.predictions, self.probabilities, self.labels
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute evaluation metrics.
        
        Returns:
            Dictionary of metrics
        """
        if self.predictions is None:
            self.get_predictions()
        
        preds = self.predictions.numpy()
        labels = self.labels.numpy()
        probs = self.probabilities.numpy()
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
            'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
            'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
            'precision_weighted': precision_score(labels, preds, average='weighted', zero_division=0),
            'recall_weighted': recall_score(labels, preds, average='weighted', zero_division=0),
            'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0)
        }
        
        # Per-class metrics
        num_classes = len(np.unique(labels))
        
        # Compute ROC-AUC for each class (one-vs-rest)
        if num_classes > 2:
            try:
                labels_bin = label_binarize(labels, classes=list(range(num_classes)))
                roc_auc_ovr = roc_auc_score(labels_bin, probs, multi_class='ovr', average='weighted')
                metrics['roc_auc_ovr'] = roc_auc_ovr
            except Exception as e:
                print(f"Could not compute ROC-AUC: {e}")
        
        return metrics
    
    def get_classification_report(self) -> str:
        """
        Get detailed classification report.
        
        Returns:
            Classification report string
        """
        if self.predictions is None:
            self.get_predictions()
        
        report = classification_report(
            self.labels.numpy(),
            self.predictions.numpy(),
            target_names=self.label_names,
            digits=4
        )
        
        return report
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        Get confusion matrix.
        
        Returns:
            Confusion matrix array
        """
        if self.predictions is None:
            self.get_predictions()
        
        cm = confusion_matrix(
            self.labels.numpy(),
            self.predictions.numpy()
        )
        
        return cm
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None,
                              normalize: bool = True) -> plt.Figure:
        """
        Plot and optionally save confusion matrix.
        
        Args:
            save_path: Path to save the figure
            normalize: Whether to normalize the matrix
            
        Returns:
            Matplotlib figure
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.label_names,
            yticklabels=self.label_names,
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_per_class_metrics(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot per-class precision, recall, and F1 scores.
        
        Args:
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        if self.predictions is None:
            self.get_predictions()
        
        preds = self.predictions.numpy()
        labels = self.labels.numpy()
        
        num_classes = len(np.unique(labels))
        
        precision = precision_score(labels, preds, average=None, zero_division=0)
        recall = recall_score(labels, preds, average=None, zero_division=0)
        f1 = f1_score(labels, preds, average=None, zero_division=0)
        
        class_names = self.label_names if self.label_names else [f'Class {i}' for i in range(num_classes)]
        
        x = np.arange(num_classes)
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        bars1 = ax.bar(x - width, precision, width, label='Precision')
        bars2 = ax.bar(x, recall, width, label='Recall')
        bars3 = ax.bar(x + width, f1, width, label='F1 Score')
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Classification Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Per-class metrics plot saved to {save_path}")
        
        return fig
    
    def plot_training_history(self, history: Dict, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot training history.
        
        Args:
            history: Training history dictionary
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        axes[0, 0].plot(history['train_loss'], label='Train Loss')
        if 'val_loss' in history:
            axes[0, 0].plot(history['val_loss'], label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        
        # Accuracy
        axes[0, 1].plot(history['train_acc'], label='Train Accuracy')
        if 'val_acc' in history:
            axes[0, 1].plot(history['val_acc'], label='Val Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        
        # Learning Rate
        if 'lr' in history:
            axes[1, 0].plot(history['lr'])
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_title('Learning Rate Schedule')
        
        # F1 Score
        if 'val_f1' in history:
            axes[1, 1].plot(history['val_f1'], label='Val F1')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1 Score')
            axes[1, 1].set_title('Validation F1 Score')
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        return fig
    
    def save_results(self, results_dir: str = 'results') -> None:
        """
        Save all evaluation results.
        
        Args:
            results_dir: Directory to save results
        """
        os.makedirs(results_dir, exist_ok=True)
        
        # Compute metrics
        metrics = self.compute_metrics()
        
        # Save metrics
        metrics_path = os.path.join(results_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to {metrics_path}")
        
        # Save classification report
        report = self.get_classification_report()
        report_path = os.path.join(results_dir, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"Classification report saved to {report_path}")
        
        # Plot and save confusion matrix
        self.plot_confusion_matrix(
            save_path=os.path.join(results_dir, 'confusion_matrix.png')
        )
        
        # Plot and save per-class metrics
        self.plot_per_class_metrics(
            save_path=os.path.join(results_dir, 'per_class_metrics.png')
        )


if __name__ == "__main__":
    # Test evaluator
    print("Testing Evaluator...")
    
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create dummy dataset
    dummy_texts = torch.randint(0, 10000, (50, 500))
    dummy_labels = torch.randint(0, 5, (50,))
    
    dataset = TensorDataset(dummy_texts, dummy_labels)
    test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    # Create dummy model
    model = nn.Linear(10000, 5)
    
    # Create evaluator
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=torch.device('cpu'),
        label_names=[f'Class {i}' for i in range(5)]
    )
    
    # Get predictions
    preds, probs, labels = evaluator.get_predictions()
    print(f"Predictions shape: {preds.shape}")
    print(f"Probabilities shape: {probs.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # Compute metrics
    metrics = evaluator.compute_metrics()
    print(f"\nMetrics: {metrics}")
    
    # Get classification report
    report = evaluator.get_classification_report()
    print(f"\nClassification Report:\n{report}")
    
    # Get confusion matrix
    cm = evaluator.get_confusion_matrix()
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Save results
    evaluator.save_results('test_results')
    
    print("\nEvaluator test completed!")
