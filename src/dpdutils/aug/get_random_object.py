import os
from pathlib import Path
import random

from dpdutils import category_name

from .split_negative_images import split_negative_objects

PICKUP_CATEGORY = ['lemon_soda3_380ml', 'sweet_coffe4_170ml', 'sweet_coffe4_185ml', 'kabosu_juice1_190ml', 'black_coffe4_390ml', 'energy_drink1_190ml']


class ObjectSelector:
    '''
    陽性/陰性オブジェクトごとに、ランダムなオブジェクトを取得するクラス'''
    def __init__(self, cropped_objects_dir: Path, negative_objects_dir: Path, pickup_categories: list =PICKUP_CATEGORY):
        self.cropped_objects_dir = cropped_objects_dir
        self.negative_objects_dir = negative_objects_dir

        # カテゴリ一覧取得
        self.category_names = category_name.get_category_names()

        # オブジェクトのファイル名一覧作成
        self.positive_object_names = {
            'train': {cat: os.listdir(cropped_objects_dir/'train'/cat) for cat in self.category_names},
            'val': {cat: os.listdir(cropped_objects_dir/'val'/cat) for cat in self.category_names}
        }

        self.negative_object_names = split_negative_objects(negative_objects_dir)

        # 陽性オブジェクト抽出時に、一部のカテゴリの抽出確率を上げて枚数を増やす
        self.pickup_list = self.category_names + pickup_categories


    def get_random_negative(self, split: str) -> Path:
        '''
        ランダムな陰性オブジェクトを抽出する'''
        img_name = random.choice(self.negative_object_names[split])
        return self.negative_objects_dir/img_name
    

    def get_random_positive(self, split: str) -> tuple[int, Path]:
        '''
        ランダムな陽性オブジェクトを抽出する'''
        cat = random.choice(self.pickup_list)
        classid = category_name.category_to_classid(cat)

        img_name = random.choice(self.positive_object_names[split][cat])
        return classid, self.cropped_objects_dir/split/cat/img_name
