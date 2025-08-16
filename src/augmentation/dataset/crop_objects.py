
import os
from pathlib import Path
from PIL import Image

from dpdutils.category_name import get_category_names, classid_to_category

from dpdutils.aug.label import load_label


def crop_objects(dataset_path: Path, save_dir: Path):
    '''
    dataset_pathの画像からオブジェクトを切り出してsave_dirに保存する'''
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)


    for train_set in ['train', 'val']:
        if not os.path.exists(save_dir/train_set):
            os.mkdir(save_dir/train_set)

            # 各カテゴリのディレクトリを作成
            for cat in get_category_names():
                os.mkdir(save_dir/train_set/cat)

        img_names = [i[:-4] for i in os.listdir(dataset_path/'images'/train_set) if i[-4:]=='.jpg']

        for img_name in img_names:
            # 画像とラベル読み込み
            img = Image.open(dataset_path/f'images/{train_set}/{img_name}.jpg')
            labels = load_label(img.size, dataset_path/f'labels/{train_set}/{img_name}.txt')

            # 各オブジェクトを切り出して保存する
            for i, label in enumerate(labels):
                obj_img = img.crop(label.coor_abs)
                category = classid_to_category(label.class_id)
                obj_img.save(save_dir/f'{train_set}/{category}/{label.class_id}_{img_name}_{i}.jpg')
        
        print(f'{train_set} cropped')

