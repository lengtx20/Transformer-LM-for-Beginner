import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config, ConfigMinimal
from model.attention import MultiHeadAttention
from model.ffn import FFN

class TransformerBlock(nn.Module):
    ''' Transformer Block for the Transformer model. '''

    def __init__(self, cfg: Config | ConfigMinimal):
        super().__init__()
        self.d_model = cfg.d_model

        self.attention = MultiHeadAttention(cfg)
        self.ffn = FFN(cfg)
        self.layer_norm1 = nn.LayerNorm(self.d_model)
        self.layer_norm2 = nn.LayerNorm(self.d_model)
   
    def forward(self, x):
        ''' Pre-LayerNorm '''
        x = x + self.attention(self.layer_norm1(x))
        x = x + self.ffn(self.layer_norm2(x))
        return x


class Transformer(nn.Module):

    def __init__(self, cfg: Config | ConfigMinimal):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_layers = cfg.n_layers
        self.context_length = cfg.context_length
        self.max_token_value = cfg.max_token_value
        self.label_smoothing = cfg.label_smoothing

        # Position Encoding
        self.token_embedding = nn.Embedding(                                            # (max_token_value + 1, d_model) -> (B, T, d_model)
            num_embeddings=self.max_token_value + 1,
            embedding_dim=self.d_model,
        )
        pe = torch.zeros(self.context_length, self.d_model)                             # (context_length, d_model) -> (T, d_model)
        position = torch.arange(self.context_length, dtype=torch.float).unsqueeze(1)    # (context_length) -> (T, 1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_encoding", pe)                                        # (context_length, d_model) -> (T, d_model)

        # Transformer Blocks
        blocks = [TransformerBlock(cfg) for _ in range(self.n_layers)]
        blocks.append(nn.LayerNorm(self.d_model))
        self.transformer_blocks = nn.Sequential(*blocks)

        # Output Layer
        self.linear = nn.Linear(self.d_model, self.max_token_value + 1)

    def forward(self, idx, targets=None):
        B, T = idx.shape                                                                # (B, T) -> (batch size, sequence length)
        x = self.token_embedding(idx) + self.pos_encoding[:T]                           # (B, T) -> (B, T, d_model) -> (B, T, d_model)
        x = self.transformer_blocks(x)
        logits = self.linear(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            label_smoothing=self.label_smoothing,
        )
        return logits, loss

    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            idx_cropped = idx[:, -self.context_length:]
            logits, loss = self.forward(idx_cropped)
            logits = logits[:, -1, :]                                                   # (B, T, max_token_value + 1) -> (B, 1, max_token_value + 1)
            probs = F.softmax(logits, dim=-1)                                           # (B, 1, max_token_value + 1) -> (B, 1, max_token_value + 1)
            idx_next = torch.multinomial(probs, num_samples=1)                          # (B, max_token_value + 1) -> (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)                                     # (B, T) -> (B, T + 1)
        return idx
