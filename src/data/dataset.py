"""
Dataset Module for Resume Classification
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
import numpy as np


class ResumeDataset(Dataset):
    """PyTorch Dataset for Resume Classification."""
    
    def __init__(self, texts: List[List[int]], labels: List[int]):
        """
        Initialize the dataset.
        
        Args:
            texts: List of encoded text sequences
            labels: List of label indices
        """
        self.texts = texts
        self.labels = labels
        
        # Convert to tensors
        self.texts_tensor = torch.tensor(texts, dtype=torch.long)
        self.labels_tensor = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (text tensor, label tensor)
        """
        return self.texts_tensor[idx], self.labels_tensor[idx]


class ResumeDataModule:
    """Data Module for managing resume data."""
    
    def __init__(self, 
                 train_texts: List[List[int]],
                 train_labels: List[int],
                 val_texts: Optional[List[List[int]]] = None,
                 val_labels: Optional[List[int]] = None,
                 test_texts: Optional[List[List[int]]] = None,
                 test_labels: Optional[List[int]] = None,
                 batch_size: int = 32,
                 num_workers: int = 0):
        """
        Initialize the data module.
        
        Args:
            train_texts: Training text sequences
            train_labels: Training labels
            val_texts: Validation text sequences
            val_labels: Validation labels
            test_texts: Test text sequences
            test_labels: Test labels
            batch_size: Batch size for DataLoaders
            num_workers: Number of data loading workers
        """
        self.train_texts = train_texts
        self.train_labels = train_labels
        self.val_texts = val_texts
        self.val_labels = val_labels
        self.test_texts = test_texts
        self.test_labels = test_labels
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def setup(self) -> None:
        """Create datasets from data splits."""
        self.train_dataset = ResumeDataset(self.train_texts, self.train_labels)
        
        if self.val_texts is not None and self.val_labels is not None:
            self.val_dataset = ResumeDataset(self.val_texts, self.val_labels)
        
        if self.test_texts is not None and self.test_labels is not None:
            self.test_dataset = ResumeDataset(self.test_texts, self.test_labels)
    
    def train_dataloader(self) -> DataLoader:
        """Get training DataLoader."""
        if self.train_dataset is None:
            self.setup()
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self) -> Optional[DataLoader]:
        """Get validation DataLoader."""
        if self.val_dataset is None:
            if self.val_texts is None:
                return None
            self.setup()
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self) -> Optional[DataLoader]:
        """Get test DataLoader."""
        if self.test_dataset is None:
            if self.test_texts is None:
                return None
            self.setup()
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    @property
    def num_classes(self) -> int:
        """Get number of classes."""
        if self.train_labels:
            return len(set(self.train_labels))
        return 0
    
    @property
    def train_size(self) -> int:
        """Get training set size."""
        return len(self.train_labels) if self.train_labels else 0
    
    @property
    def val_size(self) -> int:
        """Get validation set size."""
        return len(self.val_labels) if self.val_labels else 0
    
    @property
    def test_size(self) -> int:
        """Get test set size."""
        return len(self.test_labels) if self.test_labels else 0


def split_data(texts: List[List[int]], 
               labels: List[int],
               train_ratio: float = 0.7,
               val_ratio: float = 0.15,
               test_ratio: float = 0.15,
               random_state: int = 42) -> Tuple[List, List, List, List, List, List]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        texts: List of encoded text sequences
        labels: List of label indices
        train_ratio: Proportion of training data
        val_ratio: Proportion of validation data
        test_ratio: Proportion of test data
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_texts, train_labels, val_texts, val_labels, test_texts, test_labels)
    """
    from sklearn.model_selection import train_test_split
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # First split: train vs (val + test)
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels,
        train_size=train_ratio,
        stratify=labels,
        random_state=random_state
    )
    
    # Second split: val vs test
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels,
        train_size=val_ratio_adjusted,
        stratify=temp_labels,
        random_state=random_state
    )
    
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


if __name__ == "__main__":
    # Example usage
    sample_texts = [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25],
        [26, 27, 28, 29, 30]
    ]
    sample_labels = [0, 1, 0, 2, 1, 2]
    
    # Split data
    split = split_data(sample_texts, sample_labels, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split
    
    print(f"Train: {len(train_texts)} samples")
    print(f"Validation: {len(val_texts)} samples")
    print(f"Test: {len(test_texts)} samples")
    
    # Create data module
    data_module = ResumeDataModule(
        train_texts, train_labels,
        val_texts, val_labels,
        test_texts, test_labels,
        batch_size=2
    )
    
    # Get DataLoader
    train_loader = data_module.train_dataloader()
    for batch_texts, batch_labels in train_loader:
        print(f"Batch texts shape: {batch_texts.shape}")
        print(f"Batch labels: {batch_labels}")
        break
