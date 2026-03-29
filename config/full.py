"""Full training hyperparameters (matches train.py)."""


class Config:
    d_model = 192
    dropout = 0.2
    n_heads = 8
    n_layers = 6

    context_length = 256
    max_token_value = None

    batch_size = 16
    learning_rate = 4e-4
    weight_decay = 0.1

    max_iters = 8000
    eval_interval = 50
    eval_iters = 25

    early_stop_patience = 8
    seed = 1337

    label_smoothing = 0.05
    adamw_decoupled_weight_decay = True
    use_lr_schedule = True
    warmup_steps = 400
    min_lr = 1e-5
    grad_clip_norm = 1.0
    use_amp = True

    tiktoken_encoding = "cl100k_base"
