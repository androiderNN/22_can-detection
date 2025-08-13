from pathlib import Path
import os
import shutil

from src.open_image_dataset import extract_labels, crop_objects, download_images

dataset_dir = Path('../../download/dataset_original')
oi_dir = dataset_dir/'open_image_dataset_v7'


def crop_and_overwrite_images():
    '''
    手動ダウンロードしたデータセットから必要なオブジェクトを切り出す
    人力で選別した画像を上書きするので注意'''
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


def collect_cropped_images():
    # 切り抜き済みの画像を一つのディレクトリにまとめる
    p = dataset_dir/'detection/images_cropped'
    for d in os.listdir(p):
        for img in os.listdir(p/d):
            shutil.copy(p/d/img, '../../download/dataset_original/negative_objects/'+img)


def download_images_automatic():
    categories = ['Bottle', 'Tin can']

    for cat in categories:
        print(f'\ndownloading {cat}')
        download_images([cat], oi_dir/f'download/{cat}', True)


def collect_background_images():
    '''
    選別済みの画像をbackgroundディレクトリに移動する'''
    categories = ['Bottle', 'Tin can']

    for cat in categories:
        data_dir = oi_dir/'download'/cat/'data'
        imgs = os.listdir(dataset_dir)

        for img in imgs:
            shutil.move(data_dir/img, dataset_dir/'background_images'/img)


if __name__ == '__main__':
    pass
