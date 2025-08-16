import os
import random
from pathlib import Path
import shutil
from PIL import Image

from dpdutils.aug.label import Label, load_label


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
        raise ValueError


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


def randomhide_image(input_dataset: Path, output_dataset: Path, name: str, num_hide: int =2, train_set: str ='train'):
    '''
    画像1枚の処理を行う'''
    # パス設定
    img_dir = input_dataset/'images'/train_set
    label_dir = input_dataset/'labels'/train_set

    img_path = img_dir/f'{name}.jpg'
    label_path = label_dir/f'{name}.txt'

    # 画像とラベルのロード
    img = Image.open(img_path)
    labels = load_label(img.size, label_path)


    # 貼り付け用の画像を切り出す
    sample_obj = random.choice(labels)

    right = sample_obj.coor_abs[2]
    crop_right = get_next_object_x(right, img.size[0], labels, 'right')

    mask = [right, 0, crop_right, img.size[1]]
    mask_img = img.crop(mask)
    mask_img_width = crop_right - right


    # num_hideと物体数を比較して少ない方に合わせて塗りつぶしを行う
    for _ in range(min(num_hide, len(labels))):
        # 対象のオブジェクトの選定
        target_obj = random.choice(labels)
        labels.remove(target_obj)

        target_left = target_obj.coor_abs[0]
        target_right = target_obj.coor_abs[2]


        # 左右の座標決定
        if random.choice(['l', 'r']) == 'l':
            # 左側を隠す場合
            left_obj = get_next_object_x(target_left, img.size[0], labels, 'left')

            # 右端の確定
            min_paste_right = int(target_left + min(target_obj.size[0]*0.2, mask_img_width)) - 1
            max_paste_right = int(target_left + min(target_obj.size[0]*0.6, mask_img_width))
            paste_right = random.randint(min_paste_right, max_paste_right)

            # 左端の確定
            min_paste_left = max(left_obj, paste_right - mask_img_width)
            paste_left = random.randint(min_paste_left, target_left)

        else:
            # 右側を隠す場合
            right_obj = get_next_object_x(target_right, img.size[0], labels, 'right')

            # 左端の確定
            min_paste_left = int(target_right - min(target_obj.size[0]*0.6, mask_img_width))
            max_paste_left = int(target_right - min(target_obj.size[0]*0.2, mask_img_width)) + 1
            paste_left = random.randint(min_paste_left, max_paste_left)

            # 右端の確定
            max_paste_right = min(right_obj, paste_left + mask_img_width)
            paste_right = random.randint(target_right, max_paste_right)


        # 上下の座標決定
        inner_height = lambda : random.randint(target_obj.coor_abs[1], target_obj.coor_abs[3])
        random_height = lambda : random.choice([random.randint(0, target_obj.coor_abs[1]), random.randint(target_obj.coor_abs[3], img.size[1])])

        rnd = random.random()

        if rnd < 0.4:
            # マスクの上下端が物体に収まる
            paste_ud = [inner_height(), inner_height()]
        elif rnd < 0.95:
            # マスクの上下のうちいずれかのみ物体に収まる
            paste_ud = [inner_height(), random_height()]
        else:
            # マスクの上下端は物体外にある
            paste_ud = [random_height(), random_height()]

        paste_up = min(paste_ud)
        paste_down = max(paste_ud)


        # 貼り付け
        img.paste(
            im=mask_img.crop([0, paste_up, paste_right - paste_left, paste_down]),
            box=[paste_left, paste_up, paste_right, paste_down]
        )


    # 保存
    img.save(output_dataset/'images'/train_set/f'{name}_randomhide.jpg')
    shutil.copy(label_path, output_dataset/'labels'/train_set/f'{name}_randomhide.txt')


def randomhide(input_dataset: Path, output_dataset: Path, num_randomhide: int, n_rndhide_obj: int =2):
    for train_set in ['train', 'val']:
        print(f'\nstart generating {train_set} randomhide')
        data_names = [i[:-4] for i in os.listdir(input_dataset/'images'/train_set)]
        random.shuffle(data_names)

        n_rndhide = num_randomhide if train_set == 'train' else num_randomhide//10

        for i in range(n_rndhide):
            # 使用する画像の選定
            name = data_names[i%len(data_names)]

            # 合成の実行
            randomhide_image(
                input_dataset=input_dataset,
                output_dataset=output_dataset,
                name=name,
                num_hide=n_rndhide_obj,
                train_set=train_set
            )

        print(f'finished generating {train_set} randomhide')

