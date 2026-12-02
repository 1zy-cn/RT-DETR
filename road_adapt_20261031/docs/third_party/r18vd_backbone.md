# R18vd backbone provenance

The opt-in chapter-four R18vd implementation follows the author's RT-DETR PResNet-18 variant-d source at commit `df2a96c8c3a098567a1149bf0248da6efe6d495d`:

- https://github.com/lyuwenyu/RT-DETR/blob/df2a96c8c3a098567a1149bf0248da6efe6d495d/rtdetr_pytorch/src/nn/backbone/presnet.py
- https://github.com/lyuwenyu/RT-DETR/blob/df2a96c8c3a098567a1149bf0248da6efe6d495d/rtdetr_pytorch/src/nn/backbone/common.py

Its Apache-2.0 source license is reproduced in `r18vd_APACHE_LICENSE.txt`. Local changes expose parser-compatible stages, preserve the graph interface used by H/F/C, and keep legacy variant-b behavior separate.

The author-distributed ImageNet backbone artifact is `ResNet18_vd_pretrained_from_paddle.pth` from the author's storage release v0.1. Expected SHA256 is `911a745b62e173c8f4b9af513c2ea295428cf23f1bbfe9048381500f140fd720`. It is downloaded or supplied separately, never committed to this repository. The artifact is not a full COCO detector; its separate artifact licensing was not inferred from the source license. Initialization manifests record origin, SHA, transferred keys, generated counters and newly initialized detector components.
