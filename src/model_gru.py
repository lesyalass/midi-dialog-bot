import torch
import torch.nn as nn


class GRUModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, hidden: int = 512, n_layers: int = 2):
        super().__init__()

        # Token embedding:
        # converts each integer token into a dense vector
        self.emb = nn.Embedding(vocab_size, d_model)

        # GRU:
        # a recurrent neural network that processes the sequence step by step
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True
        )

        # Layer normalization helps stabilize training
        self.ln = nn.LayerNorm(hidden)

        # Final linear layer:
        # maps hidden states to logits over the vocabulary
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x, h=None):
        """
        x: tensor of shape (B, T)
           B = batch size
           T = sequence length

        h: optional hidden state for the GRU

        returns:
        - logits of shape (B, T, vocab_size)
        - updated hidden state h
        """
        x = self.emb(x)          # (B, T) -> (B, T, d_model)
        out, h = self.gru(x, h)  # (B, T, d_model) -> (B, T, hidden)
        out = self.ln(out)       # normalize hidden states
        logits = self.head(out)  # (B, T, hidden) -> (B, T, vocab_size)
        return logits, h