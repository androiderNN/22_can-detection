from typing import Tuple
import os
import random
from pathlib import Path
from PIL import Image

from dpdutils.errors import InvalidLabelDataError, LargeOcculusionError
from dpdutils.coordinate import coor_xyxy_to_yolo
from dpdutils.aug.label import Label, load_label
from dpdutils.aug.split_negative_images import split_negative_backgrounds
from dpdutils.aug.get_random_object import ObjectSelector
from dpdutils.aug.detect_large_occulusion import detect_large_occulusion
from dpdutils.aug.transform_color import transform_color, image_transformer

IMGTRANS = image_transformer()


def paste_one_image(bg_img: Image, labels: list[Label], obj_img: Image, obj_class: int, shrink_obj: bool =False):
    '''
    オブジェクト1つを貼り付ける
    既存のオブジェクトとの重なりを計算して適切な位置に貼り付ける
    
    labels: 既存のオブジェクトのラベルリスト
    obj_class: オブジェクトのクラス オブジェクトが検出対象でない場合は-1'''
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


    # オブジェクトの縮小
    if shrink_obj:
        # 最小サイズは100px
        max_div = obj_img.size[1] // 100
        max_div = max(max_div, 1)

        # 縮小
        obj_img = obj_img.resize(((obj_img.size[0]//max_div, obj_img.size[1]//max_div)))


    # 座標取得
    x_max = bg_img.size[0] - obj_img.size[0]
    y_max = bg_img.size[1] - obj_img.size[1]

    # 貼り付け座標決定
    x = random.randint(0, x_max)
    y = random.randint(0, y_max)

    # ラベル作成
    # 初期化時にはyolo形式のラベルを渡さなければならないがとりあえず応急処置
    coor = (x, y, x + obj_img.size[0], y + obj_img.size[1])
    label = Label(bg_img.size, obj_class, coor)
    label.coor_abs = coor
    label.coor_yolo = coor_xyxy_to_yolo(bg_img.size, coor)


    # オブジェクトの重なりが大きい場合はやりなおし
    for l in labels:
        # 既存の各オブジェクトについて判定
        if detect_large_occulusion(l.coor_abs, label.coor_abs, width_thresh=0.4, iou_thresh=0.2):
            raise LargeOcculusionError


    # 貼り付けの実行
    bg_img.paste(obj_img, (x, y))

    # obj_classが-1でない場合（すなわち貼り付けオブジェクトが検出対象の場合）はラベルを追加する
    if obj_class != -1:
        labels.append(label)


def cropmix_one_image(
        bg_img_path: Path,
        labels: list,
        obj_paths: list[Tuple[int, Path]],
        shrink_obj: bool =False,
        shuffle_color: bool =False
) -> Tuple[Image, list[Label]]:
    '''
    bg_img_pathで指定された背景画像に、obj_listから選択したオブジェクトを貼り付ける

    labels: 既存のラベルのリスト 背景がNegative画像の場合は空
    pos_obj_paths: 貼り付ける陽性オブジェクトのパスのリスト
    neg_obj_paths: 貼り付ける陰性オブジェクトのパスのリスト'''
    bg_img = Image.open(bg_img_path)
    bg_img = bg_img.convert('RGBA')

    # n_obj回貼り付けられるまで繰り返す
    # 10回貼り付けエラーが生じたら終了する
    i = 0
    num_errors = 0


    while obj_paths and num_errors < 10:
        # オブジェクト選択
        obj_class, obj_path = obj_paths.pop(0)
        obj_img = Image.open(obj_path)


        # オブジェクトのオーグメンテーション
        obj_img = IMGTRANS.transform(obj_img)

        if shuffle_color and obj_class == -1:
            obj_img = transform_color(obj_img)


        # 貼り付けの実行
        try:
            paste_one_image(bg_img, labels, obj_img, obj_class, shrink_obj)
            i += 1
        except LargeOcculusionError:
            # 貼り付け処理時に問題が生じた場合
            num_errors += 1
            continue


    # 一度も貼り付けが成功しなかった場合
    if i == 0:
        raise InvalidLabelDataError

    bg_img = bg_img.convert('RGB')
    return bg_img, labels


def cropmix(
        input_dataset_dir: Path,
        output_dataset_dir: Path,
        neg_bg_img_dir: Path,
        pos_obj_img_dir: Path,
        neg_obj_img_dir: Path,
        num_cropmix: int,
        max_obj_num: int =2,
        pos_bg_rate: float =0.5,
        pos_obj_rate: float =0.5,
        shrink_obj: bool =False,
        shuffle_color: bool =False,
        aug_name: str = 'cropmix',
        random_state: int =0
):
    '''
    背景画像へのオブジェクト貼り付けを行う
    
    max_obj_num: 1枚の背景に貼り付けるオブジェクトの最大個数
    pos_bg_rate: 背景画像に陽性画像を使用する割合
    pos_obj_rate: オブジェクトに陽性画像を使用する割合'''
    # 陰性画像のバリデーション分割
    neg_bgs = split_negative_backgrounds(neg_bg_img_dir)

    # ObjectSelectorのインスタンス化
    object_selector = ObjectSelector(
        cropped_objects_dir=pos_obj_img_dir,
        negative_objects_dir=neg_obj_img_dir,
    )

    # train/valごとにcropmix実行
    for train_set in ['train', 'val']:
        print(f'\nstart generating {train_set} {aug_name}')

        # ファイル名リスト
        pos_bg_list = [i for i in os.listdir(input_dataset_dir/'images'/train_set) if i[-4:] == '.jpg']
        pos_obj_list = [i for i in os.listdir(pos_obj_img_dir/train_set) if i[-4:] == '.jpg']


        # n_mix回cropmixを実行する
        n_mix = num_cropmix if train_set == 'train' else num_cropmix // 10

        i = 0

        while i < n_mix:
            # 乱数で陽性背景を使用するかを決定する
            if random.random() < pos_bg_rate:
                # 陽性背景を使用する場合
                bg = random.choice(pos_bg_list)
                bg_img_path = input_dataset_dir/'images'/train_set/bg
                labels = load_label(Image.open(bg_img_path).size, input_dataset_dir/f'labels/{train_set}/{bg.split('.')[0]}.txt')
            else:
                # 陰性背景を使用する場合
                bg = random.choice(neg_bgs[train_set])
                bg_img_path = neg_bg_img_dir/bg
                labels = list()


            # objectの個数を決定する
            n_obj = random.randint(1, max_obj_num)
            n_obj = min(n_obj, 5 - len(labels))


            # 使用するオブジェクトを決定する
            pos_obj_paths = list()
            neg_obj_paths = list()

            for _ in range(n_obj):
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


            # 貼り付け実行
            try:
                img, labels = cropmix_one_image(bg_img_path, labels, obj_paths, shrink_obj, shuffle_color)
            except InvalidLabelDataError:
                continue


            # 保存
            imgname = f'{bg_img_path.stem.split('.')[0]}_{aug_name}_{i}'
            img.save(output_dataset_dir/'images'/train_set/f'{imgname}.jpg')

            labels = [l.make_writable_format() for l in labels]

            with open(output_dataset_dir/'labels'/train_set/f'{imgname}.txt', 'w') as f:
                f.writelines(labels)

            i += 1
        
        print(f'finished generating {train_set} {aug_name}')
    print(f'{aug_name} finished')