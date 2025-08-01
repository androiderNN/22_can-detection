import os
from pathlib import Path
from PIL import Image


def calc_objarea(shp: list, annot: str):
    '''
    画像のサイズからアノテーションで指定されたオブジェクト領域を算出する'''


def load_label(label_path: Path):
    '''
    指定されたラベルをロードして返す'''


def calc_iou():
    '''
    渡された座標からIoUを計算する'''

def cropmix_image():
    '''
    2枚の画像の間でオブジェクトの切り抜きと合成を行う'''


def cropmix(input: Path, output: Path, num_cropmix: int):
    pass

