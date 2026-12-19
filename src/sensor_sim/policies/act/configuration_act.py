"""Hyperparameters of the ACT policy. Defaults follow LeRobot's ``ACTConfig`` except where noted."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ACTConfig:
    condition: str = "all"  # which sensors the policy reads; see sensors.measurements.SENSOR_CONDITIONS
    chunk: int = 8  # actions predicted and executed per forward pass (LeRobot: 100 at 50 Hz)
    action_dim: int = 5
    state_dim: int = 8
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1  # the original code's effective depth
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1
    weight_decay: float = 1e-4
    # Without these the from-scratch image stem collapsed within 1000 steps at
    # lr 1e-4 and the policy ran on joint angles alone.
    lr_warmup_steps: int = 500  # linear warmup, then cosine decay to 0
    grad_clip_norm: float = 1.0
    modality_dropout: float = 0.0  # chance of masking each non-RGB sensor per training sample
    dropout_rgb: bool = False  # modality_dropout also drops RGB, for policies that must work without it
    # Start every image trunk from ImageNet weights with frozen BatchNorm (policies/encoders/pretrained.py).
    # From scratch, a trunk of a multi-sensor policy often collapsed and its sensor was ignored.
    pretrained_stems: bool = False
    stem_lr_scale: float = 0.1  # learning rate of the pretrained trunks relative to train.lr

    fusion: str = "tokens"
    rgb_source: str = ""
    rgb_sha256: str = ""
    approach_steps: int = 0
