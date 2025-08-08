from pathlib import Path

from src.open_image_dataset import extract_labels, crop_objects


if __name__ == '__main__':
    dataset_dir = Path('../../download/dataset_original/open_image_dataset_v7')

    extract_labels(
        dataset_dir,
        'oidv6-train-annotations-bbox.csv',
        'extracted_labels.csv'
    )

    p = dataset_dir/'detection'
    crop_objects(
        p/'images',
        p/'labels',
        p/'images_cropped'
    )