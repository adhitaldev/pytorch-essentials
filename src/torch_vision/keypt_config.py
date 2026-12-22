"""
Data class that generally defines all the configurations for a key point
detector pipeline.
"""
from dataclasses import dataclass
from torchvision.transforms import v2 
 
@dataclass(frozen=True)
class KeyPtConfig:
    training_id: str
    train_img_dir: str
    train_anno_map: dict
    val_img_dir: str
    val_anno_map: dict
    ds_mean: tuple
    ds_std: tuple
    idx_to_classes: map
    idx_to_keypts: map
    input_size: tuple[int, int]
    batch_size: int
    score_threshold: float
    dist_threshold: float
    flip_idx_pairs: list[int]
    sigma: float
    train_transforms: v2.Transform
    val_transforms: v2.Transform
    epochs: int
    num_display_samples: int
    num_comparison_imgs: int
    output_path: str
    quick_test_iterations: int