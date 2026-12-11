# BoxMOT Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt

from __future__ import annotations

from boxmot.reid.training.recipes.base import TrainingRecipe
from boxmot.reid.training.recipes.cnn_reid import CNNReIDRecipe


class LegacyReIDRecipe(CNNReIDRecipe):
    """Legacy backbone recipe using the CNN optimization defaults."""

    def __init__(self) -> None:
        TrainingRecipe.__init__(
            self,
            family="legacy",
            name="legacy_reid",
            optimizer_name="Adam",
            grad_clip=0.0,
            default_flip_tta=False,
            default_triplet_soft_margin=False,
        )
