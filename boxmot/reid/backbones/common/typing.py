# BoxMOT Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt

from __future__ import annotations

from typing import Literal

BackboneFamily = Literal["cnn", "transformer", "hybrid", "legacy"]
RecipeName = Literal[
    "cnn_reid",
    "transformer_reid",
    "hybrid_reid",
    "legacy_reid",
    "lmbn_reid",
]
ImageSize = tuple[int, int]
