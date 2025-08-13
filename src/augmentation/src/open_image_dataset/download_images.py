
import os
from pathlib import Path
import fiftyone as fo
from fiftyone import zoo, types

CACHE_PATH = Path(os.environ['HOME'])/'fiftyone'


def download_images(categories: list[str], download_dir: Path, is_detection: bool):
    '''
    指定されたカテゴリの画像をダウンロードする'''
    # label_type指定
    if is_detection:
        label_types = ['detections']
    else:
        label_types = ['detections', 'segmentations', 'points']


    # ダウンロード実行
    # for train_set in ['train', 'validation', 'test']:
    for train_set in ['train']:
        print(train_set, 'split')

        # データセット設定
        os.makedirs(download_dir, exist_ok=True)
        dataset = zoo.load_zoo_dataset(
            'open-images-v7',
            split=train_set,
            label_types=label_types,
            classes=categories,
            max_samples=2000
        )

        # ダウンロード
        dataset.export(
            export_dir=download_dir,
            dataset_type=types.COCODetectionDataset()
        )

        # データセットを削除して、次のカテゴリのダウンロードに影響を与えないようにする
        fo.delete_dataset(dataset.name)
