
import random
from PIL import Image
import numpy as np
import albumentations as albu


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


class image_transformer:
    def __init__(self):
        '''
        検出対象のオブジェクト向けに明るさ等を変更する'''
        self.bricont = albu.RandomBrightnessContrast((-0.15, 0.15), (-0.3, 0.3), p=1)

        self.transforms = [
            albu.Blur(p=1),
            # albu.RandomSunFlare(src_radius=200, num_flare_circles_range=(3,4), p=1),
            # albu.RandomShadow(p=1)
        ]


    def transform(self, img: Image):
        '''
        画像にオーグメンテーションをかける'''
        img = np.array(img)

        img = self.bricont(image=img)['image']
        # trans = albu.OneOf(transforms=self.transforms, p=0.1)
        # img[:,:,:3] = trans(image=img[:,:,:3])['image']

        img = Image.fromarray(img)
        return img
