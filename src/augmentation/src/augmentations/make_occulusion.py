import random
import os
from pathlib import Path
from PIL import Image, ImageFile

from ..utils.errors import InvalidLabelDataError, LargeOcculusionError
from ..utils.label import Label, load_label
from ..utils.coordinate_transform import coor_abs_to_yolo


def check_overlap_edge(src_obj: Label, tgt_obj: Label, coor: list[float]):
    '''
    貼り付けによってオブジェクトの辺が隠れるかを判定する
    隠れる場合はlabelを修正する必要があるため'''
    pst_coor = coor + [coor[i] + src_obj.size[i] for i in range(2)]

    # 辺の向きごとに隠れているか判定
    horizontal = pst_coor[0] < tgt_obj.coor_abs[0] and tgt_obj.coor_abs[2] < pst_coor[2]
    vertical = pst_coor[1] < tgt_obj.coor_abs[1] and tgt_obj.coor_abs[3] < pst_coor[3]

    return horizontal or vertical


def paste_one_obj(src_img: ImageFile, target_img: ImageFile, src_label: list[Label], target_label: list[Label]):
    '''
    1オブジェクトをコピペする'''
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
        raise LargeOcculusionError


    # 合成
    cropped_img = src_img.crop(box=src_obj.coor_abs)
    target_img.paste(cropped_img, (x, y))


    # ラベル作成
    mixed_label = [src_obj.class_id] + coor_abs_to_yolo(src_img.size, [x, y, x + src_obj.size[0], y + src_obj.size[1]])
    mixed_label = [str(i) for i in mixed_label]
    mixed_label = ' '.join(mixed_label) + '\n'


    # 貼り付け先のオブジェクトを選択肢から外す
    target_label.remove(target_obj)
    mixed_label = [mixed_label, target_obj.make_writable_format()]


    return target_img, mixed_label


def make_occulusion_image(input_dataset: Path, output_dataset: Path, src: str, target: str, train_set: str, n_occulude: int =1):
    '''
    2枚の画像の間でオブジェクトの切り抜きと合成を行う'''
    # パス設定
    img_dir = input_dataset/'images'/train_set
    label_path = input_dataset/'labels'/train_set

    # 画像読み込み
    src_img = Image.open(img_dir/f'{src}.jpg')
    target_img = Image.open(img_dir/f'{target}.jpg')

    # ラベル読み込みとターゲットのラベル数チェック
    src_label = load_label(src_img.size, label_path/f'{src}.txt')
    target_label = load_label(target_img.size, label_path/f'{target}.txt')

    if len(target_label) == 5:
        raise InvalidLabelDataError


    # n_occuludeまたは制約上限回数合成を行う
    mixed_label = list()

    for _ in range(min(n_occulude, 5 - len(target_label), len(target_label))):
        target_img, mx_label = paste_one_obj(src_img, target_img, src_label, target_label)
        mixed_label.extend(mx_label)


    # ラベル作成
    target_label = [l.make_writable_format() for l in target_label]
    target_label.extend(mixed_label)


    # 保存
    target_img.save(output_dataset/'images'/train_set/f'{target}_occlusion_{src}.jpg')

    with open(output_dataset/'labels'/train_set/f'{target}_occulusion_{src}.txt', 'w') as f:
        f.writelines(target_label)


def make_occulusion(input_dataset: Path, output_dataset: Path, num_occulude: int, n_occulde_obj: int =1):
    for train_set in ['train', 'val']:
        print(f'\nstart generating {train_set} occulusion')
        data_names = [i[:-4] for i in os.listdir(input_dataset/'images'/train_set)]

        n_occl = num_occulude if train_set == 'train' else num_occulude//10

        n = 0   # 成功回数
        c = 0   # 総試行回数

        while n < n_occl:
            c += 1

            # エラーが多すぎる場合は停止
            if c >= 3*n_occl:
                print('\nocculusionの試行がnum_occuludeの3倍を超過')
                return

            # 使用する画像の選定
            src = random.choice(data_names)
            target = random.choice(data_names)

            # 合成の実行
            try:
                make_occulusion_image(input_dataset, output_dataset, src, target, train_set, n_occulde_obj)
                n += 1
            except (InvalidLabelDataError, LargeOcculusionError):
                pass

        print(f'finished generating {train_set} occulusion')

