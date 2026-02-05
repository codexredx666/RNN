"""
Data Preprocessing Module for Resume Classification
"""

import re
import string
from typing import List, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# Get English stopwords
STOPWORDS = set(stopwords.words('english'))


class ResumePreprocessor:
    """Preprocessor for resume text data."""
    
    def __init__(self, max_seq_len: int = 500, min_freq: int = 2):
        """
        Initialize the preprocessor.
        
        Args:
            max_seq_len: Maximum sequence length for tokenization
            min_freq: Minimum word frequency for vocabulary filtering
        """
        self.max_seq_len = max_seq_len
        self.min_freq = min_freq
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
        self.label_to_idx = {}
        self.idx_to_label = {}
        
    def clean_text(self, text: str) -> str:
        """
        Clean and preprocess text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers (various formats)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        text = re.sub(r'\b\d{10}\b', '', text)
        text = re.sub(r'\+\d{1,3}[-.\s]?\d{3,4}[-.\s]?\d{3,4}', '', text)
        
        # Remove special characters and digits (keep letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        # Clean text
        text = self.clean_text(text)
        
        # Tokenize
        try:
            tokens = word_tokenize(text)
        except Exception:
            # Fallback to simple split if NLTK fails
            tokens = text.split()
        
        # Remove stopwords and short tokens
        tokens = [token for token in tokens 
                  if token not in STOPWORDS and len(token) > 1]
        
        return tokens
    
    def build_vocabulary(self, texts: List[str]) -> None:
        """
        Build vocabulary from a list of texts.
        
        Args:
            texts: List of text documents
        """
        from collections import Counter
        
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            tokens = self.tokenize(text)
            word_counts.update(tokens)
        
        # Filter by minimum frequency
        filtered_words = [(word, count) for word, count in word_counts.items()
                         if count >= self.min_freq]
        
        # Sort by frequency
        filtered_words.sort(key=lambda x: (-x[1], x[0]))
        
        # Create vocabulary (0 is reserved for padding)
        self.word_to_idx = {word: idx + 1 for idx, (word, _) in enumerate(filtered_words)}
        self.word_to_idx['<PAD>'] = 0
        self.word_to_idx['<UNK>'] = len(self.word_to_idx)
        
        # Create reverse vocabulary
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab_size = len(self.word_to_idx)
        
        print(f"Vocabulary built with {self.vocab_size} words")
        print(f"Words with frequency >= {self.min_freq}: {len(filtered_words)}")
    
    def build_label_vocabulary(self, labels: List[str]) -> None:
        """
        Build label vocabulary from a list of labels.
        
        Args:
            labels: List of category labels
        """
        unique_labels = sorted(set(labels))
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        print(f"Label vocabulary built with {len(unique_labels)} categories")
        for label, idx in self.label_to_idx.items():
            print(f"  {idx}: {label}")
    
    def encode_text(self, text: str) -> List[int]:
        """
        Encode text to indices.
        
        Args:
            text: Input text string
            
        Returns:
            List of word indices
        """
        tokens = self.tokenize(text)
        indices = [self.word_to_idx.get(token, self.word_to_idx['<UNK>']) 
                   for token in tokens[:self.max_seq_len]]
        
        # Pad sequence if necessary
        if len(indices) < self.max_seq_len:
            indices = indices + [self.word_to_idx['<PAD>']] * (self.max_seq_len - len(indices))
        
        return indices
    
    def encode_label(self, label: str) -> int:
        """
        Encode label to index.
        
        Args:
            label: Input label string
            
        Returns:
            Label index
        """
        return self.label_to_idx.get(label, -1)
    
    def decode_label(self, idx: int) -> str:
        """
        Decode index to label.
        
        Args:
            idx: Label index
            
        Returns:
            Label string
        """
        return self.idx_to_label.get(idx, "Unknown")
    
    def process_dataset(self, data: List[Tuple[str, str]]) -> Tuple[List[List[int]], List[int]]:
        """
        Process entire dataset.
        
        Args:
            data: List of (text, label) tuples
            
        Returns:
            Tuple of (encoded texts, encoded labels)
        """
        texts, labels = zip(*data)
        
        # Build vocabularies if not built
        if not self.word_to_idx:
            self.build_vocabulary(list(texts))
        if not self.label_to_idx:
            self.build_label_vocabulary(list(labels))
        
        # Encode all texts and labels
        encoded_texts = [self.encode_text(text) for text in texts]
        encoded_labels = [self.encode_label(label) for label in labels]
        
        return encoded_texts, encoded_labels
    
    def save_vocabulary(self, path: str) -> None:
        """Save vocabulary to file."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'word_to_idx': self.word_to_idx,
                'idx_to_word': self.idx_to_word,
                'label_to_idx': self.label_to_idx,
                'idx_to_label': self.idx_to_label,
                'vocab_size': self.vocab_size
            }, f)
        print(f"Vocabulary saved to {path}")
    
    def load_vocabulary(self, path: str) -> None:
        """Load vocabulary from file."""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.word_to_idx = data['word_to_idx']
            self.idx_to_word = data['idx_to_word']
            self.label_to_idx = data['label_to_idx']
            self.idx_to_label = data['idx_to_label']
            self.vocab_size = data['vocab_size']
        print(f"Vocabulary loaded from {path}")


def load_resume_data(data_dir: str) -> List[Tuple[str, str]]:
    """
    Load resume data from directory.
    
    Expected structure:
    data_dir/
        category1/
            resume1.txt
            resume2.txt
            ...
        category2/
            resume1.txt
            ...
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        List of (text, category) tuples
    """
    import os
    from pathlib import Path
    
    data = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        # Try to find CSV files
        csv_files = list(data_path.glob("*.csv"))
        if csv_files:
            import pandas as pd
            for csv_file in csv_files:
                df = pd.read_csv(csv_file)
                # Try to find text and category columns
                text_col = None
                label_col = None
                
                for col in df.columns:
                    col_lower = col.lower()
                    if 'resume' in col_lower or 'text' in col_lower:
                        text_col = col
                    if 'category' in col_lower or 'label' in col_lower or 'class' in col_lower:
                        label_col = col
                
                if text_col and label_col:
                    for _, row in df.iterrows():
                        text = str(row[text_col])
                        label = str(row[label_col])
                        if text and label:
                            data.append((text, label))
                elif text_col:
                    # Assume binary classification
                    for _, row in df.iterrows():
                        text = str(row[text_col])
                        if text:
                            data.append((text, "resume"))
    else:
        # Load from category directories
        for category_dir in data_path.iterdir():
            if category_dir.is_dir():
                category = category_dir.name
                for file_path in category_dir.glob("*.txt"):
                    try:
                        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                            text = f.read()
                            if text.strip():
                                data.append((text, category))
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")
    
    return data


if __name__ == "__main__":
    # Example usage
    preprocessor = ResumePreprocessor(max_seq_len=500, min_freq=2)
    
    # Test with sample data
    sample_data = [
        ("Experienced software engineer with Python skills.", "Software Engineer"),
        ("Data scientist with machine learning expertise.", "Data Scientist"),
        ("Project manager with agile methodology experience.", "Project Manager")
    ]
    
    processed_texts, processed_labels = preprocessor.process_dataset(sample_data)
    
    print(f"Sample processed text: {processed_texts[0][:10]}...")
    print(f"Sample processed label: {processed_labels[0]}")
