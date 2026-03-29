import torch
import torch.nn as nn
from config import Config, ConfigMinimal

class FFN(nn.Module):
    ''' Feed-Forward Network for the Transformer model. '''

    def __init__(self, cfg: Config | ConfigMinimal):
        super().__init__()
        self.d_model = cfg.d_model
        self.dropout = cfg.dropout
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),                                  # (B, T, d_model) -> (B, T, d_model * 4)
            nn.GELU(),
            nn.Linear(self.d_model * 4, self.d_model),                                  # (B, T, d_model * 4) -> (B, T, d_model)
            nn.Dropout(self.dropout)
        )

    def forward(self, x):
        return self.ffn(x)                                                              # (B, T, d_model) -> (B, T, d_model)
