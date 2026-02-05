"""
Attention Mechanism for RNN-based Text Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """Self-Attention Layer for RNN outputs."""
    
    def __init__(self, hidden_dim: int, attention_dim: int = 128):
        """
        Initialize the attention layer.
        
        Args:
            hidden_dim: Dimension of RNN hidden states
            attention_dim: Dimension of attention representation
        """
        super(AttentionLayer, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        
        # Attention weights
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2 if self.bidirectional else hidden_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
            nn.Softmax(dim=1)
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim * 2 if self.bidirectional else hidden_dim, hidden_dim)
        
    def forward(self, rnn_outputs: torch.Tensor, 
                hidden_states: torch.Tensor = None) -> torch.Tensor:
        """
        Compute attention over RNN outputs.
        
        Args:
            rnn_outputs: RNN output sequence (batch, seq_len, hidden_dim * 2 if bidirectional)
            hidden_states: Optional hidden states for context
            
        Returns:
            Context vector (batch, hidden_dim)
        """
        # Compute attention weights
        attention_weights = self.attention(rnn_outputs)  # (batch, seq_len, 1)
        
        # Compute weighted sum
        context = torch.sum(attention_weights * rnn_outputs, dim=1)  # (batch, hidden_dim * 2)
        
        # Project to hidden dimension
        context = self.output_projection(context)
        
        return context, attention_weights.squeeze(-1)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention Layer."""
    
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        """
        Initialize multi-head attention.
        
        Args:
            hidden_dim: Dimension of input features
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.linear_q = nn.Linear(hidden_dim, hidden_dim)
        self.linear_k = nn.Linear(hidden_dim, hidden_dim)
        self.linear_v = nn.Linear(hidden_dim, hidden_dim)
        self.linear_out = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float))
        
    def forward(self, query: torch.Tensor, 
                key: torch.Tensor, 
                value: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        Compute multi-head attention.
        
        Args:
            query: Query tensor (batch, seq_len, hidden_dim)
            key: Key tensor (batch, seq_len, hidden_dim)
            value: Value tensor (batch, seq_len, hidden_dim)
            mask: Optional mask tensor
            
        Returns:
            Output tensor (batch, seq_len, hidden_dim)
        """
        batch_size = query.size(0)
        
        # Linear projections and reshape
        Q = self.linear_q(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.linear_k(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.linear_v(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention
        attention_output = torch.matmul(attention_weights, V)  # (batch, num_heads, seq_len, head_dim)
        
        # Reshape and concatenate
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.hidden_dim)
        
        # Final linear layer
        output = self.linear_out(attention_output)
        
        return output


class SelfAttentionClassifier(nn.Module):
    """Self-Attention based Classifier for Resume Classification."""
    
    def __init__(self, vocab_size: int, 
                 embed_dim: int,
                 hidden_dim: int,
                 num_classes: int,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 bidirectional: bool = True,
                 attention_dim: int = 128):
        """
        Initialize the classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embed_dim: Embedding dimension
            hidden_dim: RNN hidden dimension
            num_classes: Number of output classes
            num_layers: Number of RNN layers
            dropout: Dropout rate
            bidirectional: Use bidirectional RNN
            attention_dim: Attention dimension
        """
        super(SelfAttentionClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size, 
            embed_dim, 
            padding_idx=0
        )
        
        # RNN layer
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention layer
        self.attention = MultiHeadAttention(
            hidden_dim * self.num_directions,
            num_heads=4,
            dropout=dropout
        )
        
        # Classification layers
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * self.num_directions, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len)
            
        Returns:
            Output logits (batch, num_classes)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        # RNN
        rnn_output, _ = self.rnn(embedded)  # (batch, seq_len, hidden_dim * num_directions)
        
        # Self-Attention
        attention_output = self.attention(
            rnn_output, rnn_output, rnn_output
        )  # (batch, seq_len, hidden_dim * num_directions)
        
        # Global average pooling
        pooled = torch.mean(attention_output, dim=1)  # (batch, hidden_dim * num_directions)
        
        # Classification
        output = self.dropout(pooled)
        logits = self.classifier(output)
        
        return logits


if __name__ == "__main__":
    # Test attention layer
    attention = AttentionLayer(hidden_dim=256, attention_dim=128)
    rnn_outputs = torch.randn(32, 100, 512)  # batch, seq_len, hidden_dim * 2
    context, weights = attention(rnn_outputs)
    print(f"Context shape: {context.shape}")
    print(f"Weights shape: {weights.shape}")
    
    # Test multi-head attention
    mha = MultiHeadAttention(hidden_dim=512, num_heads=4)
    output = mha(rnn_outputs, rnn_outputs, rnn_outputs)
    print(f"MHA output shape: {output.shape}")
    
    # Test full classifier
    classifier = SelfAttentionClassifier(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_classes=10,
        num_layers=2,
        dropout=0.3,
        bidirectional=True
    )
    
    input_tensor = torch.randint(0, 10000, (32, 500))
    logits = classifier(input_tensor)
    print(f"Logits shape: {logits.shape}")
