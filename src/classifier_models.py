from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    source: str
    model_name: str
    input_size: int = 224


MODEL_SPECS = {
    'mobilenetv4': ModelSpec(
        key='mobilenetv4',
        display_name='MobileNetV4-Conv-Small',
        source='timm',
        model_name='mobilenetv4_conv_small.e2400_r224_in1k',
    ),
    'shufflenetv2': ModelSpec(
        key='shufflenetv2',
        display_name='ShuffleNetV2 x1.0',
        source='torchvision',
        model_name='shufflenet_v2_x1_0',
    ),
    'ghostnetv3': ModelSpec(
        key='ghostnetv3',
        display_name='GhostNetV3 1.0x',
        source='timm',
        model_name='ghostnetv3_100.in1k',
    ),
}


def build_classifier(model_key: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if model_key not in MODEL_SPECS:
        raise KeyError(f'Unknown model {model_key}. Choices: {list(MODEL_SPECS)}')
    spec = MODEL_SPECS[model_key]
    if spec.source == 'timm':
        import timm

        return timm.create_model(spec.model_name, pretrained=pretrained, num_classes=num_classes)

    if model_key == 'shufflenetv2':
        from torchvision.models import ShuffleNet_V2_X1_0_Weights, shufflenet_v2_x1_0

        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        model = shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise RuntimeError(f'No builder implemented for {model_key}')


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
