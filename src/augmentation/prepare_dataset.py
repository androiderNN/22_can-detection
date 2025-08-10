
from pathlib import Path

from src.dataset.crop_objects import crop_objects


# augmentation用に各オブジェクトを切り出しておく
crop_objects(
    Path('../../dataset/dataset_ultralytics_random'),
    Path('../../download/dataset/cropped_objects')
)
