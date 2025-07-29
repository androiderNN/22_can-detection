from pathlib import Path
import os
import cv2
from numpy import ndarray


def flip_image(img: ndarray) -> ndarray:
    '''
    引数の画像を左右反転して返す'''
    return cv2.flip(img, flipCode=1)


def flip_label(labels: list[str]) -> list:
    '''
    引数のラベルを左右反転したものに変換して返す'''
    flipped_labels = list()

    for label in labels:
        # 改行コード削除
        label.replace('\n', '')

        # 分割
        label = label.split()

        # 反転
        tmp = 1 - float(label[1])
        tmp = round(tmp, 6)
        label[1] = str(tmp)

        # 結合と文字列化
        label = ' '.join(label) + '\n'
        flipped_labels.append(label)

    return flipped_labels
        

def get_flipped_path(dir: Path, basename: str, ext: str) -> Path:
    '''
    反転後のデータのパスを作成する'''
    # ファイル名に'_flip'を付ける
    return dir/f'{basename}_flip.{ext}'


def save_flipped_dataset(dataset_path: Path):
    '''
    反転したデータセットを保存する
    データセットはYOLO形式を想定'''
    # train/valごとに処理
    # ひとまずtrainのみ増幅
    for split_type in ['train']:
        # 拡張子なしのファイル名を取得
        datas = [os.path.splitext(d)[0] for d in os.listdir(dataset_path/'images'/split_type)]

        for data in datas:
            # パスの設定
            img_path = dataset_path/'images'/split_type/f'{data}.jpg'
            label_path = dataset_path/'labels'/split_type/f'{data}.txt'

            flipped_img_path = get_flipped_path(dataset_path/'images'/split_type, data, 'jpg')
            flipped_label_path = get_flipped_path(dataset_path/'labels'/split_type, data, 'txt')

            # 画像の読み込みと反転
            img = cv2.imread(img_path)
            flipped_img = flip_image(img)

            # ラベルの読み込み
            with open(label_path, 'r') as f:
                labels = f.readlines()

            flipped_labels = flip_label(labels)

            # # 画像の保存
            cv2.imwrite(flipped_img_path, flipped_img)

            # # ラベルの保存
            with open(flipped_label_path, 'w') as f:
                f.writelines(flipped_labels)

