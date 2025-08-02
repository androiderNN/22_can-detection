import os
import random
from pathlib import Path
from PIL import Image

from utils import Label, load_label, coor_abs_to_yolo


def get_next_object(x: int, img_width: int, labels: list[Label], direction: str):
    '''
    xからdirection方向に最も近い物体を返す
    物体がない場合はNoneを返す'''
    if direction == 'right':
        # 右側に探索する
        # 適当な画像の右端から、他の物体の左端または画像の端までの距離を算出する
        min_x = img_width
        obj = None

        for l in labels:
            if x < l.coor_abs[0] < min_x:   # lがxより右側の物体
                min_x = l.coor_abs[0]
                obj = l

        return obj

    elif direction == 'left':
        # 左側に探索する
        max_x = 0
        obj = None

        for l in labels:
            if max_x < l.coor_abs[2] < x:
                max_x = l.coor_abs[2]
                obj = l

        return obj

    else:
        ValueError


def get_next_object_x(x: int, img_width: int, labels: list[Label], direction: str):
    '''
    xからdirection方向に最も近い物体の座標を返す
    物体がない場合は画像の端を返す'''
    obj = get_next_object(x, img_width, labels, direction)

    if obj:
        if direction == 'left':
            return obj.coor_abs[2]
        else:
            return obj.coor_abs[0]
    else:
        if direction == 'left':
            return 0
        else:
            return img_width


def randomhide_image(input: Path, output: Path, name: str, num_hide: int =2, train_set: str ='train'):
    '''
    画像1枚の処理を行う'''
    # パス設定
    img_dir = input/'images'/train_set
    label_dir = input/'labels'/train_set

    # 画像とラベルのロード
    img = Image.open(img_dir/f'{name}.jpg')
    labels = load_label(img.size, label_dir/f'{name}.txt')


    # 貼り付け用の画像を切り出す
    sample_obj = random.choice(labels)

    right = sample_obj.coor_abs[2]
    crop_right = get_next_object_x(right, img.size[0], labels, 'right')

    mask = [right, 0, crop_right, img.size[1]]
    mask_img = img.crop(mask)
    mask_img_width = crop_right - right


    # num_hideと物体数を比較して少ない方に合わせて塗りつぶしを行う
    created_labels = list()

    for _ in range(min(num_hide, len(labels))):
        # 対象のオブジェクトの選定
        target_obj = random.choice(labels)
        labels.remove(target_obj)

        target_left = target_obj.coor_abs[0]
        target_right = target_obj.coor_abs[2]


        # 座標決定
        if random.choice(['l', 'r']) == 'l':
            # 左側を隠す場合
            left_obj = get_next_object_x(target_left, img.size[0], labels, 'left')

            # 右端の確定
            max_paste_right = int(target_left + min(target_obj.size[0]*0.6, mask_img_width))
            paste_right = random.randint(target_left + 10, max_paste_right)

            # 左端の確定
            min_paste_left = max(left_obj, paste_right - mask_img_width)
            paste_left = random.randint(min_paste_left, target_left)

            # ラベル作成
            coor_yolo = coor_abs_to_yolo(img.size, [paste_right] + target_obj.coor_abs[1:])
        else:
            # 右側を隠す場合
            right_obj = get_next_object_x(target_right, img.size[0], labels, 'right')

            # 左端の確定
            min_paste_left = int(target_right - min(target_obj.size[0]*0.6, mask_img_width))
            paste_left = random.randint(min_paste_left, target_right - 10)

            # 右端の確定
            max_paste_right = min(right_obj, paste_left + mask_img_width)
            paste_right = random.randint(target_right, max_paste_right)

            # ラベル作成
            coor_yolo = coor_abs_to_yolo(img.size, target_obj.coor_abs[:2] + [paste_left] + [target_obj.coor_abs[3]])

        # 貼り付け
        img.paste(
            im=mask_img.crop([0, 0, paste_right - paste_left, img.size[1]]),
            box=[paste_left, 0, paste_right, img.size[1]]
        )


        # ラベル追加
        created_labels.append(Label(img.size, target_obj.class_id, coor_yolo))


    # 保存
    # img.save(output/'images'/train_set/f'{name}_randomhide.jpg')
    img.save(output/f'images/{name}_randomhide.jpg')

    labels.extend(created_labels)
    labels = [l.make_writable_format() for l in labels]

    # with open(output/'labels'/train_set/f'{name}_randomhide.txt', 'w') as f:
    with open(output/f'labels/{name}_randomhide.txt', 'w') as f:
        f.writelines(labels)


def randomhide(input: Path, output: Path, num_randomhide: int, make_val: bool =True):
    # ディレクトリとファイル名の設定
    if make_val:
        sets = ['train', 'val']
    else:
        sets = ['train']

    for train_set in sets:
        print(f'\nstart generating {train_set} randomhide')
        data_names = [i[:-4] for i in os.listdir(input/'images'/train_set)]

        n_rndhide = num_randomhide if train_set == 'train' else num_randomhide//10

        for _ in range(n_rndhide):
            # 使用する画像の選定
            src = random.choice(data_names)

            # 合成の実行
            randomhide_image(input, output, n_rndhide, train_set=train_set)

        print(f'finished generating {train_set} randomhide')

