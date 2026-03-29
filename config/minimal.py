"""Minimal training hyperparameters (matches train_minimal.py)."""


class ConfigMinimal:
    d_model = 64
    dropout = 0.1
    n_heads = 4
    n_layers = 8
    context_length = 16
    max_token_value = None
    label_smoothing = 0.0

    batch_size = 4
    learning_rate = 1e-3
    max_iters = 5000
    seed = 1337

    tiktoken_encoding = "cl100k_base"
