
import os
from pathlib import Path
from PIL import Image
import shutil


def add_background(src_dir: Path, bg_img_dir: Path):
    '''
    src_dirの画像から横広の画像をbg_img_dirにコピーする'''
    imgs = [i for i in os.listdir(src_dir) if i[-4:] == '.jpg']

    for img in imgs:
        img_path = src_dir/img

        # 縦横比チェック
        i = Image.open(img_path)

        if i.size[0] < i.size[1] * 0.9:
            continue

        # コピー
        shutil.copy(img_path, bg_img_dir/img)

