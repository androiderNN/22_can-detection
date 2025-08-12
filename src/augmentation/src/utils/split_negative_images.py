
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

TEST_SIZE = 0.2
RANDOM_STATE = 0


def split_negative_backgrounds(neg_bg_img_dir: Path, test_size: float =TEST_SIZE, random_state: int =RANDOM_STATE) -> dict[str: list]:
    '''
    陰性背景画像をtrain/validation分割して返す'''
    neg_bg_list = [i for i in os.listdir(neg_bg_img_dir) if i[-4:] == '.jpg']

    neg_bgs = dict()
    neg_bgs['train'], neg_bgs['val'] = train_test_split(neg_bg_list, test_size=test_size, random_state=random_state)

    return neg_bgs


def split_negative_objects(neg_obj_img_dir: Path, test_size: float =TEST_SIZE, random_state: int =RANDOM_STATE) -> dict[str: list]:
    '''
    陰性オブジェクト画像をtrain/validation分割して返す'''
    neg_obj_list = [i for i in os.listdir(neg_obj_img_dir) if i[-4:] == '.jpg']

    neg_objs = dict()
    neg_objs['train'], neg_objs['val'] = train_test_split(neg_obj_list, test_size=test_size, random_state=random_state)

    return neg_objs

