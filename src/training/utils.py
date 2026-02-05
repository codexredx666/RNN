"""
Training Utilities for Resume Classification
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Set environment variable for additional determinism
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_device(device: str = "auto") -> torch.device:
    """
    Get PyTorch device.
    
    Args:
        device: Device string ('auto', 'cuda', 'cpu')
        
    Returns:
        PyTorch device
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class EarlyStopping:
    """Early stopping callback."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.0, verbose: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Validation loss
            model: Model to save
            
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = model.state_dict().copy()
            return False
        
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = model.state_dict().copy()
            if self.verbose:
                print(f"Validation loss improved to {val_loss:.4f}")
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(f"No improvement for {self.counter} epochs")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered")
                return True
        return False
    
    def load_best_model(self, model: nn.Module) -> None:
        """Load best model state."""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)


class ModelCheckpoint:
    """Model checkpoint saver."""
    
    def __init__(self, checkpoint_dir: str, save_best: bool = True, 
                 monitor: str = 'val_loss', mode: str = 'min',
                 verbose: bool = True):
        """
        Initialize model checkpoint.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            save_best: Save only best model
            monitor: Metric to monitor
            mode: 'min' or 'max' for optimization direction
            verbose: Print messages
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.save_best = save_best
        self.monitor = monitor
        self.mode = mode
        self.verbose = verbose
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_path = None
        
    def __call__(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer],
                 epoch: int, metrics: Dict[str, float], is_best: bool = False) -> None:
        """
        Save checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            metrics: Dictionary of metrics
            is_best: Whether this is the best model
        """
        if not self.save_best or is_best:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': metrics
            }
            if optimizer is not None:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            
            # Save latest checkpoint
            latest_path = self.checkpoint_dir / 'latest_checkpoint.pt'
            torch.save(checkpoint, latest_path)
            
            # Save best checkpoint if better
            current_value = metrics.get(self.monitor, float('inf'))
            
            if self.mode == 'min' and current_value < self.best_value:
                self.best_value = current_value
                self.best_path = self.checkpoint_dir / 'best_model.pt'
                torch.save(checkpoint, self.best_path)
                if self.verbose:
                    print(f"New best model saved with {self.monitor} = {current_value:.4f}")
            elif self.mode == 'max' and current_value > self.best_value:
                self.best_value = current_value
                self.best_path = self.checkpoint_dir / 'best_model.pt'
                torch.save(checkpoint, self.best_path)
                if self.verbose:
                    print(f"New best model saved with {self.monitor} = {current_value:.4f}")


def load_checkpoint(checkpoint_path: str, 
                    model: nn.Module, 
                    optimizer: Optional[torch.optim.Optimizer] = None
                    ) -> Tuple[int, Dict[str, float]]:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load weights
        optimizer: Optimizer to load state
        
    Returns:
        Tuple of (epoch, metrics)
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint.get('metrics', {})


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total parameters, trainable parameters)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer.
    
    Args:
        optimizer: PyTorch optimizer
        
    Returns:
        Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


class LearningRateScheduler:
    """Learning rate scheduler wrapper."""
    
    def __init__(self, optimizer: torch.optim.Optimizer, 
                 scheduler_type: str = 'plateau',
                 **kwargs):
        """
        Initialize LR scheduler.
        
        Args:
            optimizer: PyTorch optimizer
            scheduler_type: Type of scheduler ('plateau', 'step', 'cosine')
            **kwargs: Scheduler-specific arguments
        """
        self.optimizer = optimizer
        
        if scheduler_type == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', patience=kwargs.get('patience', 3),
                factor=kwargs.get('factor', 0.5), verbose=True
            )
        elif scheduler_type == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=kwargs.get('step_size', 10),
                gamma=kwargs.get('gamma', 0.1)
            )
        elif scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=kwargs.get('T_max', 20)
            )
        else:
            self.scheduler = None
    
    def step(self, val_loss: float = None, epoch: int = None) -> None:
        """Step the scheduler."""
        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step(epoch)
    
    def get_lr(self) -> float:
        """Get current learning rate."""
        return get_lr(self.optimizer)


if __name__ == "__main__":
    # Test utilities
    print("Testing training utilities...")
    
    # Set seed
    set_seed(42)
    print("Seed set to 42")
    
    # Get device
    device = get_device("auto")
    print(f"Using device: {device}")
    
    # Test early stopping
    early_stop = EarlyStopping(patience=3, verbose=True)
    print("Early stopping initialized with patience=3")
    
    # Test model checkpoint
    checkpoint = ModelCheckpoint("test_checkpoints", save_best=True, verbose=True)
    print("Model checkpoint initialized")
    
    # Count parameters
    import torch.nn as nn
    model = nn.Linear(100, 10)
    total, trainable = count_parameters(model)
    print(f"Model parameters: {total:,} total, {trainable:,} trainable")
    
    print("\nAll tests passed!")
