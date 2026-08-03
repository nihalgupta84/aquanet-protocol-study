"""timm baseline wrappers.

Every baseline is a stock timm model with a seven-way classifier. Nothing is customised:
the point of the study is that the training protocol, not the architecture code, decides
the ranking.
"""
import timm

# Short name used on the command line and in every result tag -> timm identifier.
TIMM_ALIAS = {
    'resnet50': 'resnet50',
    'densenet121': 'densenet121',
    'efficientnet_b0': 'efficientnet_b0',
    'mobilenetv2': 'mobilenetv2_100',
    'convnext_tiny': 'convnext_tiny',
    'swin_tiny': 'swin_tiny_patch4_window7_224',
    'deit_small': 'deit_small_patch16_224',
    'vit_small': 'vit_small_patch16_224',
}

BASELINES = tuple(TIMM_ALIAS)


def build_baseline(name, num_classes=7, pretrained=True):
    return timm.create_model(TIMM_ALIAS.get(name.lower(), name),
                             pretrained=pretrained, num_classes=num_classes)
