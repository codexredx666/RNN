"""
RNN-based Text Classifier for Resume Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RNNClassifier(nn.Module):
    """
    RNN-based Text Classifier with optional Attention mechanism.
    
    Supports LSTM, GRU, and vanilla RNN with bidirectional option.
    """
    
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 128,
                 hidden_dim: int = 256,
                 num_classes: int = -1,
                 num_layers: int = 2,
                 rnn_type: str = 'lstm',
                 dropout: float = 0.3,
                 bidirectional: bool = True,
                 use_attention: bool = True,
                 attention_dim: int = 128):
        """
        Initialize the RNN Classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embed_dim: Dimension of word embeddings
            hidden_dim: Dimension of RNN hidden states
            num_classes: Number of output classes
            num_layers: Number of RNN layers
            rnn_type: Type of RNN ('lstm', 'gru', 'rnn')
            dropout: Dropout probability
            bidirectional: Use bidirectional RNN
            use_attention: Use attention mechanism
            attention_dim: Dimension of attention representation
        """
        super(RNNClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.num_directions = 2 if bidirectional else 1
        
        # Word embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0  # 0 is reserved for padding
        )
        
        # RNN layer
        rnn_input_dim = embed_dim
        self.rnn = self._create_rnn(rnn_input_dim, hidden_dim, num_layers, bidirectional, dropout)
        
        # Attention layer
        if use_attention:
            self.attention = AttentionLayer(hidden_dim, attention_dim)
        
        # Classification head
        final_dim = hidden_dim * self.num_directions
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def _create_rnn(self, input_dim: int, hidden_dim: int, 
                    num_layers: int, bidirectional: bool, dropout: float) -> nn.Module:
        """
        Create RNN module based on type.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden dimension
            num_layers: Number of layers
            bidirectional: Use bidirectional
            dropout: Dropout rate
            
        Returns:
            RNN module
        """
        rnn_kwargs = {
            'input_size': input_dim,
            'hidden_size': hidden_dim,
            'num_layers': num_layers,
            'batch_first': True,
            'bidirectional': bidirectional,
            'dropout': dropout if num_layers > 1 else 0
        }
        
        if self.rnn_type.lower() == 'lstm':
            return nn.LSTM(**rnn_kwargs)
        elif self.rnn_type.lower() == 'gru':
            return nn.GRU(**rnn_kwargs)
        elif self.rnn_type.lower() == 'rnn':
            return nn.RNN(**rnn_kwargs)
        else:
            raise ValueError(f"Unknown RNN type: {self.rnn_type}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len)
            
        Returns:
            Tuple of (logits, attention_weights)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        # RNN
        rnn_output, hidden_state = self.rnn(embedded)
        
        # Handle different hidden state types (LSTM has hidden and cell states)
        if self.rnn_type.lower() == 'lstm':
            hidden = hidden_state[0]  # (num_layers * num_directions, batch, hidden_dim)
        else:
            hidden = hidden_state
        
        # Get final hidden state from appropriate layer
        # For bidirectional, use both directions
        if self.bidirectional:
            # Concatenate last forward and backward hidden states
            if self.rnn_type.lower() == 'lstm':
                forward_h = hidden[-2]  # Last layer, forward direction
                backward_h = hidden[-1]  # Last layer, backward direction
            else:
                forward_h = hidden[-2]
                backward_h = hidden[-1]
            final_hidden = torch.cat([forward_h, backward_h], dim=-1)
        else:
            # Use last layer's hidden state
            if self.rnn_type.lower() == 'lstm':
                final_hidden = hidden[-1]
            else:
                final_hidden = hidden[-1]
        
        # Apply attention if enabled
        attention_weights = None
        if self.use_attention:
            context, attention_weights = self.attention(rnn_output, hidden)
            # Use context vector for classification
            combined = context + final_hidden  # Residual connection
        else:
            combined = final_hidden
        
        # Classification
        output = self.dropout(combined)
        logits = self.classifier(output)
        
        return logits, attention_weights
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability tensor
        """
        logits, _ = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted class indices
        """
        logits, _ = self.forward(x)
        return torch.argmax(logits, dim=-1)


class AttentionLayer(nn.Module):
    """Simple attention layer for RNN outputs."""
    
    def __init__(self, hidden_dim: int, attention_dim: int = 128):
        super(AttentionLayer, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        
        # Attention weights
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
            nn.Softmax(dim=1)
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, rnn_outputs: torch.Tensor, 
                hidden_states: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention over RNN outputs.
        
        Args:
            rnn_outputs: RNN output sequence (batch, seq_len, hidden_dim)
            hidden_states: Optional hidden states
            
        Returns:
            Tuple of (context vector, attention weights)
        """
        # Compute attention weights
        attention_weights = self.attention(rnn_outputs)  # (batch, seq_len, 1)
        
        # Compute weighted sum
        context = torch.sum(attention_weights * rnn_outputs, dim=1)  # (batch, hidden_dim)
        
        # Project to hidden dimension
        context = self.output_projection(context)
        
        return context, attention_weights.squeeze(-1)


class ResidualRNNClassifier(nn.Module):
    """
    Enhanced RNN Classifier with residual connections and layer normalization.
    """
    
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 128,
                 hidden_dim: int = 256,
                 num_classes: int = -1,
                 num_layers: int = 2,
                 rnn_type: str = 'lstm',
                 dropout: float = 0.3,
                 bidirectional: bool = True):
        """
        Initialize the Residual RNN Classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embed_dim: Dimension of word embeddings
            hidden_dim: Dimension of RNN hidden states
            num_classes: Number of output classes
            num_layers: Number of RNN layers
            rnn_type: Type of RNN
            dropout: Dropout probability
            bidirectional: Use bidirectional RNN
        """
        super(ResidualRNNClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_directions = 2 if bidirectional else 1
        self.final_dim = hidden_dim * self.num_directions
        
        # Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Initial projection
        self.input_projection = nn.Linear(embed_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # RNN layers with residual connections
        self.rnn_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            rnn_input_dim = hidden_dim if i == 0 else hidden_dim * self.num_directions
            
            rnn = nn.LSTM(
                input_size=rnn_input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout if i < num_layers - 1 else 0
            )
            self.rnn_layers.append(rnn)
            self.layer_norms.append(nn.LayerNorm(hidden_dim * self.num_directions))
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(self.final_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len)
            
        Returns:
            Tuple of (logits, None)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        # Initial projection
        projected = self.input_projection(embedded)
        normalized = self.input_norm(projected)
        
        # RNN with residual connections
        rnn_output = normalized
        for i, (rnn, norm) in enumerate(zip(self.rnn_layers, self.layer_norms)):
            residual = rnn_output
            rnn_output, _ = rnn(rnn_output)
            rnn_output = norm(rnn_output + residual)  # Residual connection
        
        # Global pooling
        pooled = torch.mean(rnn_output, dim=1)  # (batch, final_dim)
        
        # Classification
        output = self.dropout(pooled)
        logits = self.classifier(output)
        
        return logits, None


if __name__ == "__main__":
    # Test basic RNN classifier
    print("Testing RNN Classifier...")
    
    model = RNNClassifier(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_classes=10,
        num_layers=2,
        rnn_type='lstm',
        dropout=0.3,
        bidirectional=True,
        use_attention=True
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    input_tensor = torch.randint(0, 10000, (32, 500))  # batch, seq_len
    logits, attention_weights = model(input_tensor)
    
    print(f"Input shape: {input_tensor.shape}")
    print(f"Logits shape: {logits.shape}")
    if attention_weights is not None:
        print(f"Attention weights shape: {attention_weights.shape}")
    
    # Test GRU
    print("\nTesting GRU...")
    gru_model = RNNClassifier(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_classes=10,
        rnn_type='gru'
    )
    logits, _ = gru_model(input_tensor)
    print(f"GRU Logits shape: {logits.shape}")
    
    # Test without attention
    print("\nTesting without attention...")
    no_attn_model = RNNClassifier(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_classes=10,
        use_attention=False
    )
    logits, _ = no_attn_model(input_tensor)
    print(f"No attention logits shape: {logits.shape}")
    
    # Test residual classifier
    print("\nTesting Residual RNN Classifier...")
    res_model = ResidualRNNClassifier(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_classes=10,
        num_layers=3
    )
    logits, _ = res_model(input_tensor)
    print(f"Residual Logits shape: {logits.shape}")
    print(f"Residual Model parameters: {sum(p.numel() for p in res_model.parameters()):,}")
