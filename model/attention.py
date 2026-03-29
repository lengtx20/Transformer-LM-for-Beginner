import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config, ConfigMinimal


class SingleHeadAttention(nn.Module):
    ''' Single-head Attention mechanism for the Transformer model. '''

    def __init__(self, cfg: Config | ConfigMinimal):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_size = self.d_model // self.n_heads
        self.context_length = cfg.context_length
        self.dropout = cfg.dropout

        self.key = nn.Linear(self.d_model, self.head_size)
        self.query = nn.Linear(self.d_model, self.head_size)
        self.value = nn.Linear(self.d_model, self.head_size)
        self.dropout = nn.Dropout(self.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(self.context_length, self.context_length)))

    def forward(self, x):
        B, T, C = x.shape                                                               # B: batch size, T: sequence length, C: embedding dimension = d_model
        assert T <= self.context_length
        assert C == self.d_model

        k = self.key(x)                                                                 # (B, T, C) -> (B, T, head_size)
        q = self.query(x)                                                               # (B, T, C) -> (B, T, head_size)
        v = self.value(x)                                                               # (B, T, C) -> (B, T, head_size)

        weights = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)                    # (B, T, T)
        masked_weights = weights.masked_fill(self.mask[:T, :T] == 0, float('-inf'))  # (B, T, T)
        weights = F.softmax(masked_weights, dim=-1)                                     # (B, T, T)
        weights = self.dropout(weights)
        att = weights @ v                                                               # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return att


class MultiHeadAttention(nn.Module):
    ''' Multi-head Attention mechanism for the Transformer model. '''

    def __init__(self, cfg: Config | ConfigMinimal):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout

        self.attention_heads = nn.ModuleList([SingleHeadAttention(cfg) for _ in range(self.n_heads)])
        self.projection = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(self.dropout)
    
    def forward(self, x):
        atts = torch.cat(                                                               # (B, T, d_model) -> (B, T, n_heads * head_size)
            [head(x) for head in self.attention_heads],
            dim=-1,
        )
        atts = self.projection(atts)                                                    # (B, T, n_heads * head_size) -> (B, T, d_model)
        atts = self.dropout(atts)                                                       # (B, T, d_model) -> (B, T, d_model)
        return atts
