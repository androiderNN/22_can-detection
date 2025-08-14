
from typing import Tuple
from numpy import ndarray
import cv2

from .utils import calc_iou

IOU_THRESH = 0.80


def concat_img(img: ndarray) -> ndarray:
    '''
    画像を左右反転させて結合する'''
    # 左右反転
    flipped_img = cv2.flip(img, 1)

    # 縦横比に応じて結合
    if img.shape[0] < img.shape[1]:
        # 画像の横幅が縦幅より大きい場合
        concatted_img = cv2.vconcat([img, flipped_img])
    else:
        # 画像の縦幅が横幅より大きい場合
        concatted_img = cv2.hconcat([img, flipped_img])
    
    return concatted_img


def calc_original_coor(img_shp: Tuple, box: list) -> list:
    '''
    連結済みの画像での検出座標を元の画像での座標に変換する
    bboxのフォーマット: [x_min, y_min, width, height]'''
    box = list(box)

    img_y, img_x = img_shp[0], img_shp[1]
    x1, y1, width, height = box

    # 縦横比に応じて計算
    if img_y < img_x:
        # 画像の横幅が縦幅より大きい場合
        if y1 > img_y:
            # オブジェクトが反転エリアにある場合
            box[1] -= img_y
            box[0] = img_x - x1 - width
        elif y1 < img_y < y1 + height:
            # オブジェクトが境界をまたいでいる場合
            pass

    else:
        # 画像の縦幅が横幅より大きい場合
        if x1 > img_x:
            # オブジェクトが反転エリアにある場合
            box[0] -= img_x
            box[0] = img_x - box[0] - width
        elif x1 < img_x < x1 + width:
            # オブジェクトが境界をまたいでいる場合
            pass
    
    return box


def merge_predictions(img_shp: Tuple, preds: list[dict]) -> dict:
    '''
    画像を反転して検出した結果から、元の画像でのオブジェクトに変換する
    preds: [{'category_id': int, 'bbox': list, 'score': float}]'''
    # 反転前の座標に変換
    for p in preds:
        p['bbox'] = calc_original_coor(img_shp, p['bbox'])

    # 信頼度の高い順にソート
    preds = sorted(preds, key=lambda x: x['score'], reverse=True)


    # 信頼度の高いものから順に取り出し、同一のオブジェクトがなければ追加する
    merged_preds = list()

    for p in preds:
        # 予測結果が5つ得られた時点で離脱
        if len(merged_preds) >= 5:
            break

        # 同じオブジェクトが追加されていれば次に移る
        box_exist = False

        for op in merged_preds:
            if calc_iou(p['bbox'], op['bbox']) >= IOU_THRESH:
                box_exist = True
                break

        if not box_exist:
            merged_preds.append(p)


    return merged_preds

