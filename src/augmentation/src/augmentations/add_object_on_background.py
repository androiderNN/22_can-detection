
import os
import random
from pathlib import Path
from PIL import Image

from ..utils.label import Label


def add_obj_on_bg_image(bg_img_path: Path, obj_dir: Path, obj_list: list, n_obj: int =2):
    '''
    bg_img_pathで指定された背景画像に、obj_listsから選択したオブジェクトを貼り付ける'''
    bg_img = Image.open(bg_img_path)


    # 貼り付けたオブジェクトのラベル
    label_list = list()
    n = 0


    # n_obj回貼り付けられるまで繰り返す
    while n < n_obj:
        # オブジェクト選択
        obj_name = random.choice(obj_list)

        # ファイル名からクラス抽出
        obj_class = int(obj_name.split('_')[0])
        obj_img = Image.open(obj_dir/obj_name)


        # 座標取得
        x_max = bg_img.size[0] - obj_img.size[0]
        y_max = bg_img.size[1] - obj_img.size[1]

        # オブジェクトが背景画像より大きい場合
        if x_max < 0 or y_max < 0:
            continue


        # 貼り付け座標決定と貼り付け実行
        x = random.randint(0, x_max)
        y = random.randint(0, y_max)

        bg_img.paste(obj_img, (x, y))


        # ラベル作成
        label = Label(bg_img.size, obj_class, (x, y, x + obj_img.size[0], y + obj_img.size[1]))
        label_list.append(label)

        n += 1


    return bg_img, label_list


def add_obj_on_background(bg_img_dir: Path, obj_img_dir: Path, dataset_dir: Path, n_addobj: int, n_obj: int=2):
    '''
    背景画像へのオブジェクト貼り付けを実行する'''
    # ファイル名リスト
    bg_list = [i for i in os.listdir(bg_img_dir) if i[-4:] == '.jpg']
    obj_list = [i for i in os.listdir(obj_img_dir) if i[-4:] == '.jpg']


    for train_set in ['train', 'val']:
        n_add = n_addobj if train_set == 'train' else n_addobj // 10

        for i in range(n_add):
            bg = random.choice(bg_list)


            # 貼り付け実行
            img, labels = add_obj_on_bg_image(bg_img_dir/bg, obj_img_dir, obj_list, n_obj)
            labels = [l.make_writable_format() for l in labels]


            # 保存
            imgname = f'{bg.split('.')[0]}_objadd_{i}'
            img.save(dataset_dir/'images'/train_set/f'{imgname}.jpg')

            with open(dataset_dir/'labels'/train_set/f'{imgname}.txt', 'w') as f:
                f.writelines(labels)
