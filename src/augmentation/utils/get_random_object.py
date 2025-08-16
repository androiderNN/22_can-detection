import os
from pathlib import Path
import random

from dpdutils import category_name

from .split_negative_images import split_negative_objects


NEGATIVE_OBJECTS = split_negative_objects('../../download/dataset_original/negative_objects')

CATEGORY_NAME = category_name.get_category_names()
IMG_NAMES = {
    'train': {cat: os.listdir(os.path.join('../../download/dataset/cropped_objects/train', cat)) for cat in CATEGORY_NAME},
    'val': {cat: os.listdir(os.path.join('../../download/dataset/cropped_objects/val', cat)) for cat in CATEGORY_NAME}
}

# PICKUP_CATEGORYからは3倍の確率で選択されるようにする
PICKUP_CATEGORY = ['lemon_soda3_380ml', 'sweet_coffe4_170ml']
CAT_NAMES = CATEGORY_NAME + PICKUP_CATEGORY*2


def get_random_negative(neg_obj_dir: Path, split: str):
    '''
    ランダムな陰性オブジェクトの画像パスを返す'''
    img = random.choice(NEGATIVE_OBJECTS[split])
    return neg_obj_dir/img


def get_random_positive(pos_obj_dir: Path, split: str):
    '''
    ランダムな陰性オブジェクトのクラスidと画像パスを返す
    カテゴリを決定してからオブジェクトを選択することでカテゴリごとのデータ数の差を小さくする'''
    cat = random.choice(CAT_NAMES)
    classid = category_name.category_to_classid(cat)

    img = random.choice(IMG_NAMES[split][cat])
    return classid, pos_obj_dir/split/cat/img
