import random
import os
from pathlib import Path
from PIL import Image

from utils import IncorrectLabelData, Label, coor_abs_to_yolo


def load_label(img_shape: tuple, label_path: Path) -> list[Label]:
    '''
    指定されたラベルをロードして返す'''
    with open(label_path, 'r') as f:
        labels = f.readlines()

    labels = [l.replace('\n', '').split() for l in labels]

    # labelに変換
    labels = [Label(img_shape, int(l[0]), [float(i) for i in l[1:]]) for l in labels]
    return labels


def check_overlap_edge(src_obj: Label, tgt_obj: Label, coor: list[float]):
    '''
    貼り付けによってオブジェクトの辺が隠れるかを判定する
    隠れる場合はlabelを修正する必要があるため'''
    pst_coor = coor + [coor[i] + src_obj.size[i] for i in range(2)]

    # 辺の向きごとに隠れているか判定
    horizontal = pst_coor[0] < tgt_obj.coor_abs[0] and tgt_obj.coor_abs[2] < pst_coor[2]
    vertical = pst_coor[1] < tgt_obj.coor_abs[1] and tgt_obj.coor_abs[3] < pst_coor[3]

    return horizontal or vertical


def cropmix_image(input: Path, output: Path, src: str, target: str, train_set):
    '''
    2枚の画像の間でオブジェクトの切り抜きと合成を行う'''
    # パス設定
    img_dir = input/'images'/train_set
    label_path = input/'labels'/train_set

    # 画像読み込み
    src_img = Image.open(img_dir/f'{src}.jpg')
    target_img = Image.open(img_dir/f'{target}.jpg')

    # ラベル読み込みとターゲットのラベル数チェック
    src_label = load_label(src_img.size, label_path/f'{src}.txt')
    target_label = load_label(target_img.size, label_path/f'{target}.txt')

    if len(target_label) == 5:
        raise IncorrectLabelData


    # 対象のオブジェクトの選定
    src_obj = random.choice(src_label)
    target_obj = random.choice(target_label)


    # 貼り付け先の座標の決定
    x = random.randint(target_obj.coor_abs[0] - src_obj.size[0], target_obj.coor_abs[2])
    y = random.randint(target_obj.coor_abs[1] - src_obj.size[1], target_obj.coor_abs[3])

    x = min(target_img.size[0] - src_obj.size[0] - 1, max(0, x))
    y = min(target_img.size[1] - src_obj.size[1] - 1, max(0, y))

    # 貼り付けによって辺が隠れないか判定
    # 隠れる場合は離脱
    if check_overlap_edge(src_obj, target_obj, [x, y]):
        raise IncorrectLabelData


    # 合成
    cropped_img = src_img.crop(box=src_obj.coor_abs)
    target_img.paste(cropped_img, (x, y))


    # ラベル作成
    target_label = [l.make_writable_format() for l in target_label]

    mixed_label = [src_obj.class_id] + coor_abs_to_yolo(src_img.size, [x, y, x + src_obj.size[0], y + src_obj.size[1]])
    mixed_label = [str(i) for i in mixed_label]
    mixed_label = ' '.join(mixed_label) + '\n'

    target_label.append(mixed_label)


    # 保存
    target_img.save(output/'images'/train_set/f'{target}_cropmix_{src}.jpg')

    with open(output/'labels'/train_set/f'{target}_cropmix_{src}.txt', 'w') as f:
        f.writelines(target_label)


def cropmix(input: Path, output: Path, num_cropmix: int, make_val: bool =False):
    # ディレクトリとファイル名の設定
    if make_val:
        sets = ['train', 'val']
    else:
        sets = ['train']

    for train_set in sets:
        print(f'start generating {train_set} cropmix')
        data_names = [i[:-4] for i in os.listdir(input/'images'/train_set)]

        n_crpmx = num_cropmix if train_set == 'train' else num_cropmix//10

        n = 0   # 成功回数
        c = 0   # 総試行回数

        while n < n_crpmx:
            c += 1

            # エラーが多すぎる場合は停止
            if c >= 3*n_crpmx:
                print('\ncropmixの試行がnum_cropmixの3倍を超過')
                return

            # 使用する画像の選定
            src = random.choice(data_names)
            target = random.choice(data_names)

            # 合成の実行
            try:
                cropmix_image(input, output, src, target, train_set)
                n += 1
            except IncorrectLabelData:
                pass

        print(f'finished generating {train_set} cropmix')

