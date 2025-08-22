from typing import Tuple
import random
import os
from pathlib import Path
from PIL import Image, ImageFile

from dpdutils.errors import InvalidLabelDataError, LargeOcculusionError
from dpdutils.coordinate import coor_xyxy_to_yolo
from dpdutils.aug.label import Label, load_label
from dpdutils.aug.get_random_object import ObjectSelector
from dpdutils.aug.detect_large_occulusion import detect_large_occulusion
from dpdutils.aug.transform_color import transform_color, image_transformer

IMGTRANS = image_transformer()


def paste_one_obj(bg_img: Image, target_obj: Label, obj_img: Image, obj_class: int):
    '''
    1オブジェクトをコピペする
    オブジェクトが負例でない場合はアノテーションの文字列を返す'''
    # オブジェクトを背景の縦幅の1/5以上の範囲で縮小
    max_div = int(obj_img.size[1] // (bg_img.size[1]/5))
    max_div = max(max_div, 1)

    min_div = int(obj_img.size[1] // (bg_img.size[1]))
    min_div = max(max_div, 1)

    if max_div == 1:
        div = 1
    else:
        div = random.randint(min_div, max_div)

    obj_img = obj_img.resize((obj_img.size[0]//div, obj_img.size[1]//div))


    # 貼り付け先の座標の決定
    obj_width, obj_height = obj_img.size

    x = random.randint(target_obj.coor_abs[0] - obj_width, target_obj.coor_abs[2])
    y = random.randint(target_obj.coor_abs[1] - obj_height, target_obj.coor_abs[3])

    x = min(bg_img.size[0] - obj_width - 1, max(0, x))
    y = min(bg_img.size[1] - obj_height - 1, max(0, y))


    # オブジェクトの重なりが大きい場合は離脱
    paste_coor = [x, y, x + obj_width, y + obj_height]

    if detect_large_occulusion(target_obj.coor_abs, paste_coor, width_thresh=0.4, iou_thresh=0.2):
        raise LargeOcculusionError


    # 合成
    bg_img.paste(obj_img, (x, y))

    # ラベル作成
    if obj_class != -1:
        obj_annot = [obj_class] + coor_xyxy_to_yolo(bg_img.size, [x, y, x + obj_img.size[0], y + obj_img.size[1]])
        obj_annot = [str(i) for i in obj_annot]
        obj_annot = ' '.join(obj_annot) + '\n'

        return obj_annot
    else:
        return


def make_occulusion_image(
        bg_img: Image,
        labels: list[Label],
        obj_paths: list[Tuple[int, Path]],
        n_occulude: int,
        shuffle_color: bool =False
) -> list[str]:
    '''
    背景画像にオブジェクトを合成し、書き込み形式のアノテーションを返す'''
    # ラベル数チェック
    if len(labels) == 5:
        raise InvalidLabelDataError


    # n_occuludeまたは制約上限回数合成を行う
    pasted_annot = list()

    n_paste = min(n_occulude, 5 - len(labels), len(labels))
    i = 0
    num_erros = 0


    while i < n_paste and num_erros < 5:
        # 貼り付け先選定
        target_obj = random.choice(labels)

        # 貼り付けオブジェクト決定
        obj_class, obj_path = obj_paths[0]
        obj_img = Image.open(obj_path)


        # オブジェクトのオーグメンテーション
        obj_img = IMGTRANS.transform(obj_img)

        if shuffle_color and obj_class == -1:
            obj_img = transform_color(obj_img)


        # 貼り付け
        try:
            obj_label = paste_one_obj(bg_img, target_obj, obj_img, obj_class)
        except LargeOcculusionError:
            num_erros += 1
            continue


        # オブジェクトがラベルを返した場合は追加
        if obj_label:
            pasted_annot.append(obj_label)

        # 貼り付け先オブジェクトを選択肢から除外
        labels.remove(target_obj)
        pasted_annot.append(target_obj.make_writable_format())

        # 貼り付けオブジェクトを削除
        _ = obj_paths.pop(0)


        i += 1


    # 貼り付けがすべて失敗した場合
    if i == 0:
        raise InvalidLabelDataError

    # ラベルをすべて書き込み形式に変換して返す
    labels = [l.make_writable_format() for l in labels]
    return labels + pasted_annot


def make_occulusion(
        input_dataset: Path,
        output_dataset: Path,
        pos_obj_img_dir: Path,
        neg_obj_img_dir: Path,
        num_occulude: int,
        n_occulude_obj: int =1,
        pos_obj_rate: float =0.5,
        shuffle_color: bool =False,
        random_state: int =0
):
    '''
    背景画像へのオブジェクト貼り付けを行う
    
    n_occulde_obj: 1枚の背景に貼り付けるオブジェクトの最大個数
    pos_obj_rate: オブジェクトに陽性画像を使用する割合'''
    # ObjectSelectorのインスタンス化
    object_selector = ObjectSelector(
        cropped_objects_dir=pos_obj_img_dir,
        negative_objects_dir=neg_obj_img_dir,
    )

    # train/valごとに実行
    for train_set in ['train', 'val']:
        print(f'\nstart generating {train_set} occulusion')

        # パスの設定
        bg_names = [i[:-4] for i in os.listdir(input_dataset/'images'/train_set)]

        # 試行回数の設定
        n_occl = num_occulude if train_set == 'train' else num_occulude//10

        n = 0   # 成功回数
        c = 0   # 総試行回数


        while n < n_occl:
            c += 1

            # エラーが多すぎる場合は停止
            if c >= 3*n_occl:
                print('\nocculusionの試行がnum_occuludeの3倍を超過')
                return


            # 背景選択
            bg_name = random.choice(bg_names)
            bg_img_path = input_dataset/'images'/train_set/f'{bg_name}.jpg'
            bg_img = Image.open(bg_img_path)

            bg_img = bg_img.convert('RGBA')

            bg_label_path = input_dataset/'labels'/train_set/f'{bg_name}.txt'
            labels = load_label(bg_img.size, bg_label_path)


            # オブジェクト選択
            pos_obj_paths = list()
            neg_obj_paths = list()

            for _ in range(n_occulude_obj):
                # 乱数で陽性オブジェクトを使用するか決定する
                if random.random() < pos_obj_rate:
                    # 陽性オブジェクトを使用する場合
                    class_id, img_path = object_selector.get_random_positive(train_set)
                    pos_obj_paths.append((class_id, img_path))
                else:
                    # 陰性オブジェクトを使用する場合
                    img_path = object_selector.get_random_negative(train_set)
                    neg_obj_paths.append((-1, img_path))

            # 陽性オブジェクトと陰性オブジェクトを統合する
            # (クラスid, パス)の形式に変換する 陰性オブジェクトのクラスは-1
            obj_paths = pos_obj_paths + neg_obj_paths


            # 合成の実行
            try:
                # make_occulusion_image(input_dataset, output_dataset, src, target, train_set, n_occulde_obj)
                annots = make_occulusion_image(bg_img, labels, obj_paths, n_occulude_obj, shuffle_color)
                n += 1
            except InvalidLabelDataError:
                continue


            # 保存
            bg_img = bg_img.convert('RGB')
            bg_img.save(output_dataset/'images'/train_set/f'{bg_name}_occulusion.jpg')

            with open(output_dataset/'labels'/train_set/f'{bg_name}_occulusion.txt', 'w') as f:
                f.writelines(annots)


        print(f'finished generating {train_set} occulusion')