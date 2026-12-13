"""Hyperparameters of the diffusion policy. Defaults follow LeRobot's ``DiffusionConfig`` except where noted."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiffusionConfig:
    condition: str = "all"  # which sensors the policy reads; see sensors.measurements.SENSOR_CONDITIONS
    n_obs_steps: int = 2
    horizon: int = 16  # actions denoised per sample, starting at the oldest observation step
    chunk: int = 8  # actions executed per sample (LeRobot's n_action_steps)
    action_dim: int = 5
    state_dim: int = 8
    spatial_softmax_num_keypoints: int = 32
    imu_features: int = 64
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    num_train_timesteps: int = 100
    beta_start: float = 0.0001
    beta_end: float = 0.02
    clip_sample_range: float = 1.0
    # DDIM with 8 steps (LeRobot samples with DDPM over all 100 by default), so a
    # chunk costs the 8 noise-net calls counted in envs.timing.
    num_inference_steps: int = 8
    sample_seed: int = 0  # seed of the starting-noise stream; every chunk draws fresh noise from it
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    modality_dropout: float = 0.0  # chance of zeroing each non-RGB sensor's features per training sample
    dropout_rgb: bool = False  # modality_dropout also drops RGB, for policies that must work without it
    # Start every image trunk from ImageNet weights with frozen BatchNorm (policies/encoders/pretrained.py).
    # From scratch, a trunk of a multi-sensor policy often collapsed and its sensor was ignored.
    pretrained_stems: bool = False
    stem_lr_scale: float = 0.1  # learning rate of the pretrained trunks relative to train.lr
