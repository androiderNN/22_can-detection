
import os
import random
from pathlib import Path
from PIL import Image

from ..utils.label import Label
from ..utils.coordinate_transform import coor_abs_to_yolo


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


        # 貼り付け座標決定
        x = random.randint(0, x_max)
        y = random.randint(0, y_max)

        # ラベル作成
        # 初期化時にはyolo形式のラベルを渡さなければならないがとりあえず応急処置
        coor = (x, y, x + obj_img.size[0], y + obj_img.size[1])
        label = Label(bg_img.size, obj_class, coor)
        label.coor_abs = coor
        label.coor_yolo = coor_abs_to_yolo(bg_img.size, coor)


        # オブジェクトの重なりが大きい場合はやりなおし
        l_x1, l_y1, l_x2, l_y2 = label.coor_abs
        flag = False

        for l in label_list:
            x1, y1, x2, y2 = l.coor_abs
            vertices = [[x1, y1], [x1, y2], [x2, y1], [x2, y2]]

            # 各頂点が新規ラベル内に入っているか
            vertices = [l_x1<v[0]<l_x2 and l_y1<v[1]<l_y2 for v in vertices]

            # 2頂点以上が内包されている場合
            if sum(vertices) >= 2:
                flag = True
                break

        if flag:
            continue


        # 貼り付けの実行とラベル追加
        bg_img.paste(obj_img, (x, y))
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
