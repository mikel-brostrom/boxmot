# BoxMOT Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt

"""Lazy ReID backbone registry exports."""

from boxmot.reid.backbones.registry import (
    BACKBONE_REGISTRY,
    BACKBONE_SPECS,
    BackboneSpec,
    BackboneVariant,
    build_backbone,
    get_backbone_builder,
    get_backbone_spec,
    register_variant,
    registered_backbone_names,
)

__all__ = [
    "BACKBONE_REGISTRY",
    "BACKBONE_SPECS",
    "BackboneSpec",
    "BackboneVariant",
    "build_backbone",
    "get_backbone_builder",
    "get_backbone_spec",
    "register_variant",
    "registered_backbone_names",
]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
