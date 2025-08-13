
import random
from PIL import Image


def transform_color(img: Image):
    '''
    画像の色をランダムに変更して返す'''
    rgb = img.split()

    if len(rgb) != 3:
        # チャンネル数が少ない場合
        return img

    # 色入れ替え
    rgb = [i for i in rgb]
    random.shuffle(rgb)

    return Image.merge('RGB', rgb)
