"""ImageNet weights for the ResNet-18 trunks. Only training loads them; a checkpoint holds its own weights."""

from __future__ import annotations

import torch
from torch import nn

from sensor_sim.paths import cache_root
from sensor_sim.policies.encoders.modules import FrozenBatchNorm, ResNetTrunk
from sensor_sim.utils.events import event_line

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
"""torchvision's ``ResNet18_Weights.IMAGENET1K_V1``, which ACT and LeRobot use. The name holds the checksum."""
NORM_KEYS = ("weight", "bias", "running_mean", "running_var")


def imagenet_weights() -> dict[str, torch.Tensor]:
    """The published weights, downloaded once (45 MB) to ``<cache>/torchvision``."""
    return torch.hub.load_state_dict_from_url(
        URL, model_dir=str(cache_root() / "torchvision"), map_location="cpu", progress=False, check_hash=True
    )


def trunk_state(weights: dict[str, torch.Tensor], channels: int) -> dict[str, torch.Tensor]:
    """torchvision's names to the trunk's. The classifier is dropped.

    An input that does not have three channels gets the mean of the color filters, scaled so that the
    response keeps its size.
    """
    state = {f"stem.1.{key}": weights[f"bn1.{key}"] for key in NORM_KEYS}
    first = weights["conv1.weight"]
    if channels != first.shape[1]:
        first = first.mean(dim=1, keepdim=True).repeat(1, channels, 1, 1) * (first.shape[1] / channels)
    state["stem.0.weight"] = first
    for index in range(8):
        source, target = f"layer{index // 2 + 1}.{index % 2}", f"layers.{index}"
        for number in (1, 2):
            state[f"{target}.conv{number}.weight"] = weights[f"{source}.conv{number}.weight"]
            for key in NORM_KEYS:
                state[f"{target}.norm{number}.{key}"] = weights[f"{source}.bn{number}.{key}"]
        if f"{source}.downsample.0.weight" in weights:
            state[f"{target}.skip.0.weight"] = weights[f"{source}.downsample.0.weight"]
            for key in NORM_KEYS:
                state[f"{target}.skip.1.{key}"] = weights[f"{source}.downsample.1.{key}"]
    return state


def load_imagenet(policy: nn.Module) -> int:
    """Start every pretrained-style trunk of ``policy`` from the ImageNet weights. Returns how many."""
    trunks = [module for module in policy.modules() if isinstance(module, ResNetTrunk)]
    trunks = [trunk for trunk in trunks if isinstance(trunk.stem[1], FrozenBatchNorm)]
    weights = imagenet_weights() if trunks else {}
    for trunk in trunks:
        channels = trunk.get_parameter("stem.0.weight").shape[1]
        trunk.load_state_dict(trunk_state(weights, channels))
    event_line("pretrained_stems", trunks=len(trunks), weights=URL.rsplit("/", 1)[-1])
    return len(trunks)


def trunk_parameters(policy: nn.Module) -> list[nn.Parameter]:
    """Trainable weights of every image trunk (not the stereo cross-attention, which starts from scratch)."""
    return [p for module in policy.modules() if isinstance(module, ResNetTrunk) for p in module.parameters()]
