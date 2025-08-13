from pathlib import Path
import os
import shutil
from PIL import Image

from src.open_image_dataset import extract_labels, crop_objects, download_images, crop_objects_from_automatic_download

dataset_dir = Path('../../download/dataset_original')
oi_dir = dataset_dir/'open_image_dataset_v7'


def crop_and_overwrite_images():
    '''
    手動ダウンロードしたデータセットから必要なオブジェクトを切り出す
    人力で選別した画像を上書きするので注意'''
    extract_labels(
        oi_dir,
        'oidv6-train-annotations-bbox.csv',
        'extracted_labels.csv'
    )

    p = oi_dir/'detection'
    crop_objects(
        p/'images',
        p/'images_cropped',
        p/'extracted_labels.csv'
    )


def download_images_automatic():
    '''
    指定カテゴリの画像を自動ダウンロードする
    選別後の画像を上書きするので注意'''
    # 作成済みの画像をリストアップする
    exist_images = set(os.listdir(dataset_dir/'background_images'))


    # カテゴリごとに処理
    categories = ['Tin can']

    for cat in categories:
        print(f'\ndownloading {cat}')

        cat_path = oi_dir/f'download/{cat}'
        download_images([cat], cat_path, True)

        # すでに背景に追加済みの画像は削除
        for img in os.listdir(cat_path/'data'):
            if img in exist_images:
                os.remove(cat_path/'data'/img)


def collect_background_images():
    '''
    選別済みの画像をbackgroundディレクトリに移動する'''
    categories = ['Bottle', 'Tin can']

    for cat in categories:
        data_dir = oi_dir/'download'/cat/'data'
        imgs = os.listdir(data_dir)

        for img in imgs:
            img_path = data_dir/img

            # カラーチャンネルがRGBでない場合は変換する
            image = Image.open(img_path)

            if image.mode != 'RGB':
                image = image.convert('RGB')
                image.save(img_path)

            # 移動
            shutil.move(img_path, dataset_dir/'background_images'/img)


if __name__ == '__main__':
    pass
