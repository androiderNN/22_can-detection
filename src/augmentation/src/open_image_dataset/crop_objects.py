import os
from pathlib import Path
from PIL import Image
import pandas as pd


LABEL_DICT = {
    '/m/02jnhm': 'can',
    '/m/0271t': 'drink',
    '/m/04dr76w': 'bottle',
    '/m/01599': 'beer'
}


def check_bbox(x1, y1, x2, y2):
    '''
    入力されたbboxのサイズを判定する
    基準以下ならTrueを返す'''
    width = x2 - x1
    height = y2 - y1

    # 幅/高さが閾値以下
    if width < 50 or height < 100:
        return True

    # 高さが幅の0.7倍~3.5倍におさまるか判定する
    if not 0.7*width < height < 3.5*width:
        return True

    return False


def crop_objects_image(img_path: Path, object_dir: Path, labels: pd.DataFrame):
    '''
    特定の画像からオブジェクトを切り出す'''
    img_id = img_path.stem
    img = Image.open(img_path)

    # 関連するアノテーションのみ抜き出し
    label = labels.loc[labels['ImageID']==img_id, ['LabelName', 'XMin', 'YMin', 'XMax', 'YMax']]


    # オブジェクト切り出し
    for i, obj in label.iterrows():
        obj = obj.to_list()

        # クラスID取得
        category = obj[0]

        if category not in LABEL_DICT.keys():
            continue

        category = LABEL_DICT[category]


        # bboxチェック
        x, y = img.size
        coor_abs = [obj[1]*x, obj[2]*y, obj[3]*x, obj[4]*y]

        if check_bbox(*coor_abs):
            continue


        # クロップ
        img_cropped = img.crop(coor_abs)

        # 保存
        img_cropped.save(object_dir/f'{img_id}_{i}_{category}.jpg')


def crop_objects(image_dir: Path, object_dir: Path, label_path: Path):
    '''
    手動ダウンロードした画像からボトル等の画像を切り出して保存する'''
    if not os.path.exists(object_dir):
        os.makedirs(object_dir)

    # 画像リストアップ
    img_names = [f for f in os.listdir(image_dir) if f[-4:] == '.jpg']

    # ラベルロード
    labels = pd.read_csv(label_path)

    for img_name in img_names:
        crop_objects_image(
            image_dir/img_name,
            object_dir,
            labels
        )

    print('crop finished')
