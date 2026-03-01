from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class AblationCondition:
    """
    Specifies a single ablation condition.

    Parameters
    ----------
    name:
        Short identifier used in filenames and table rows.
    use_augmentation:
        If False, train split uses val-style transforms (resize + normalise only).
    use_pretrained:
        If False, model is randomly initialised.
    use_class_weights:
        If False, unweighted CrossEntropyLoss is used.
    image_size:
        (H, W) fed to AugmentationConfig.
    description:
        Human-readable summary for the LaTeX table caption.
    """

    name: str
    use_augmentation: bool
    use_pretrained: bool
    use_class_weights: bool
    image_size: Tuple[int, int]
    description: str


def get_ablation_conditions(baseline_size: Tuple[int, int] = (224, 224)) -> List[AblationCondition]:
    """
    Return the four standard ablation conditions plus a full baseline.

    Conditions
    ----------
    baseline      : all components enabled at full resolution
    no_aug        : augmentation disabled
    no_pretrain   : random initialisation
    no_weighting  : unweighted loss
    low_res       : image_size = (112, 112)
    """
    low_res: Tuple[int, int] = (
        baseline_size[0] // 2,
        baseline_size[1] // 2,
    )

    return [
        AblationCondition(
            name="baseline",
            use_augmentation=True,
            use_pretrained=True,
            use_class_weights=True,
            image_size=baseline_size,
            description="Full pipeline (all components enabled)",
        ),
        AblationCondition(
            name="no_aug",
            use_augmentation=False,
            use_pretrained=True,
            use_class_weights=True,
            image_size=baseline_size,
            description="No data augmentation",
        ),
        AblationCondition(
            name="no_pretrain",
            use_augmentation=True,
            use_pretrained=False,
            use_class_weights=True,
            image_size=baseline_size,
            description="Random initialisation (no pretrained weights)",
        ),
        AblationCondition(
            name="no_weighting",
            use_augmentation=True,
            use_pretrained=True,
            use_class_weights=False,
            image_size=baseline_size,
            description="Unweighted CrossEntropy (no class balancing)",
        ),
        AblationCondition(
            name="low_res",
            use_augmentation=True,
            use_pretrained=True,
            use_class_weights=True,
            image_size=low_res,
            description=f"Reduced resolution {low_res[0]}×{low_res[1]}",
        ),
    ]
