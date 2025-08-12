from pathlib import Path
import os
import shutil

from src.open_image_dataset import extract_labels, crop_objects_manual, download_images

dataset_dir = Path('../../download/dataset_original/open_image_dataset_v7')


def crop_and_overwrite_images():
    '''
    ダウンロードしたデータセットから必要なオブジェクトを切り出す
    人力で選別した画像を上書きするので注意'''
    extract_labels(
        dataset_dir,
        'oidv6-train-annotations-bbox.csv',
        'extracted_labels.csv'
    )

    p = dataset_dir/'detection'
    crop_objects_manual(
        p/'images',
        p/'labels',
        p/'images_cropped'
    )


def collect_cropped_images():
    # 切り抜き済みの画像を一つのディレクトリにまとめる
    p = dataset_dir/'detection/images_cropped'
    for d in os.listdir(p):
        for img in os.listdir(p/d):
            shutil.copy(p/d/img, '../../download/dataset_original/negative_objects/'+img)


def download_images_automatic():
    categories = ['Bathroom accessory', 'Bookcase', 'Bottle', 'Tin can']

    for cat in categories:
        print(f'\ndownloading {cat}')
        download_images([cat], f'../../download/dataset_original/open_image_dataset_v7/download/{cat}', True)


if __name__ == '__main__':
    pass
