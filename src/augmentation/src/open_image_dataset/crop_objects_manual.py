import os
from pathlib import Path
from PIL import Image
import pandas as pd


LABEL_DICT = {
    '/m/02jnhm': 'can',
    '/m/0271t': 'drink',
    '/m/04dr76w': 'bottle'
}


def crop_objects_image(img_path: Path, label_path: Path, object_dir: Path, filename: str):
    '''
    特定の画像からオブジェクトを切り出す'''
    img = Image.open(img_path)
    label = pd.read_csv(label_path, sep=' ', header=None)

    if not os.path.exists(object_dir):
        os.makedirs(object_dir)


    # オブジェクト切り出し
    for i, obj in label.iterrows():
        obj = obj.to_list()

        # クラスID取得
        category = obj[0]
        
        if category not in LABEL_DICT.keys():
            continue

        category = LABEL_DICT[category]


        # ディレクトリ作成
        dirname = object_dir/filename

        if not os.path.exists(dirname):
            os.mkdir(dirname)


        # クロップ
        x, y = img.size
        coor_abs = [obj[1]*x, obj[2]*y, obj[3]*x, obj[4]*y]
        img_cropped = img.crop(coor_abs)

        # 保存
        img_cropped.save(dirname/f'{filename}_{i}_{category}.jpg')


def crop_objects_manual(image_dir: Path, label_dir: Path, object_dir: Path):
    '''
    各画像からボトル等の画像を切り出して保存する'''
    img_ids = [f[:-4] for f in os.listdir(image_dir) if f[-4:] == '.jpg']

    for img_id in img_ids:
        crop_objects_image(
            image_dir/f'{img_id}.jpg',
            label_dir/f'{img_id}.txt',
            object_dir,
            img_id
        )
