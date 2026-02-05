"""
Training Module for Resume Classification
"""

import os
import time
import json
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .utils import EarlyStopping, ModelCheckpoint, get_lr


class Trainer:
    """Training class for RNN Resume Classifier."""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader],
                 optimizer: torch.optim.Optimizer,
                 criterion: nn.Module,
                 device: torch.device,
                 config: Dict):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            criterion: Loss function
            device: Training device
            config: Training configuration dictionary
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.config = config
        
        # Extract config parameters
        self.num_epochs = config.get('num_epochs', 20)
        self.clip_norm = config.get('clip_norm', 5.0)
        self.log_interval = config.get('log_interval', 10)
        self.save_interval = config.get('save_interval', 1)
        self.early_stopping_patience = config.get('early_stopping_patience', 5)
        
        # Initialize callbacks
        log_dir = config.get('log_dir', 'logs')
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.early_stopping_patience,
            verbose=True
        )
        
        # Model checkpoint
        model_dir = config.get('model_dir', 'models')
        self.checkpoint = ModelCheckpoint(
            model_dir,
            save_best=True,
            monitor='val_loss',
            mode='min',
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.num_epochs}",
            leave=False
        )
        
        for batch_idx, (texts, labels) in enumerate(progress_bar):
            texts = texts.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits, _ = self.model(texts)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.clip_norm
                )
            
            # Optimizer step
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            current_loss = loss.item()
            current_acc = correct / total
            progress_bar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.4f}'
            })
            
            # Log to tensorboard
            if batch_idx % self.log_interval == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Loss/train_step', current_loss, global_step)
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        if self.val_loader is None:
            return 0.0, 0.0
        
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for texts, labels in self.val_loader:
            texts = texts.to(self.device)
            labels = labels.to(self.device)
            
            logits, _ = self.model(texts)
            loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def train(self) -> Dict:
        """
        Train the model.
        
        Returns:
            Training history dictionary
        """
        best_val_loss = float('inf')
        best_val_acc = 0.0
        start_time = time.time()
        
        print(f"Starting training for {self.num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Device: {self.device}")
        print("-" * 50)
        
        for epoch in range(self.num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Get current learning rate
            current_lr = get_lr(self.optimizer)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            # Log epoch summary
            print(f"\nEpoch {epoch+1}/{self.num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            if self.val_loader:
                print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            print(f"  LR: {current_lr:.6f}")
            
            # TensorBoard logging
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            if self.val_loader:
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('LR', current_lr, epoch)
            
            # Save checkpoint
            if (epoch + 1) % self.save_interval == 0:
                self.checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    {'val_loss': val_loss, 'val_acc': val_acc},
                    is_best=val_loss < best_val_loss
                )
            
            # Update best model tracking
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
            
            # Early stopping check
            if self.val_loader:
                should_stop = self.early_stopping(val_loss, self.model)
                if should_stop:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        if self.early_stopping.best_model_state is not None:
            self.model.load_state_dict(self.early_stopping.best_model_state)
            print(f"\nLoaded best model with val_loss: {self.early_stopping.best_loss:.4f}")
        
        # Final validation
        final_val_loss, final_val_acc = self.validate()
        print(f"\nFinal Validation - Loss: {final_val_loss:.4f} | Acc: {final_val_acc:.4f}")
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.1f}s")
        
        # Close tensorboard writer
        self.writer.close()
        
        # Save training history
        history_path = 'results/training_history.json'
        os.makedirs('results', exist_ok=True)
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")
        
        return self.history
    
    def get_predictions(self, data_loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get predictions from the model.
        
        Args:
            data_loader: Data loader
            
        Returns:
            Tuple of (predictions, probabilities, labels)
        """
        self.model.eval()
        
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for texts, labels in data_loader:
                texts = texts.to(self.device)
                
                logits, probs = self.model(texts)
                preds = torch.argmax(probs, dim=-1)
                
                all_preds.append(preds.cpu())
                all_probs.append(probs.cpu())
                all_labels.append(labels)
        
        return (
            torch.cat(all_preds),
            torch.cat(all_probs),
            torch.cat(all_labels)
        )


if __name__ == "__main__":
    # Test trainer with dummy data
    print("Testing Trainer...")
    
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create dummy dataset
    dummy_texts = torch.randint(0, 10000, (100, 500))
    dummy_labels = torch.randint(0, 10, (100,))
    
    dataset = TensorDataset(dummy_texts, dummy_labels)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    # Create dummy model
    model = nn.Linear(10, 10)
    
    # Create trainer
    config = {
        'num_epochs': 2,
        'clip_norm': 5.0,
        'log_interval': 10,
        'save_interval': 1,
        'early_stopping_patience': 5,
        'log_dir': 'logs',
        'model_dir': 'models'
    }
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cpu')
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        config=config
    )
    
    # Train
    history = trainer.train()
    print(f"\nTraining completed with {len(history['train_loss'])} epochs")
    
    print("\nTrainer test passed!")
