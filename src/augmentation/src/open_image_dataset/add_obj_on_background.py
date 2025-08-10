
import os
from pathlib import Path
from PIL import Image

from ..utils.label import Label, load_label
from ..utils.coordinate_transform import coor_abs_to_yolo


def add_obj_on_bg_image(bg_img_path: Path, obj_lists: list, name: str):
    '''
    bg_img_pathで指定された背景画像に、obj_listsから選択したオブジェクトを貼り付ける'''
    pass


def add_obj_on_background():
    pass
