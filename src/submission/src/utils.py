
from typing import Tuple
from numpy import ndarray
import cv2


def calc_iou(bbox_1, bbox_2):
    '''
    IoUを計算する
    bboxのフォーマット: [x_min, y_min, width, height]'''
    # [x_min, y_min, width, height] -> [x_min, y_min, x_max, y_max]
    box1_x1, box1_y1, box1_w, box1_h = bbox_1
    box1_x2 = box1_x1 + box1_w
    box1_y2 = box1_y1 + box1_h

    box2_x1, box2_y1, box2_w, box2_h = bbox_2
    box2_x2 = box2_x1 + box2_w
    box2_y2 = box2_y1 + box2_h

    # 1. 積集合(intersection)の座標を計算
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)

    # 2. 積集合の面積を計算
    # 幅や高さが負の場合は、重なりがないため面積は0
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection_area = inter_width * inter_height

    # 3. 各バウンディングボックスの面積を計算
    bbox_1_area = box1_w * box1_h
    bbox_2_area = box2_w * box2_h

    # 4. 和集合(union)の面積を計算
    union_area = bbox_1_area + bbox_2_area - intersection_area

    # 5. IoUを計算
    # ゼロ除算を避ける
    if union_area > 0:
        iou = intersection_area / union_area
    else:
        iou = 0.0

    return iou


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
            # 高さを引く
            box[1] -= height
        elif y1 < img_y < y1 + height:
            # オブジェクトが境界をまたいでいる場合
            pass

    else:
        # 画像の縦幅が横幅より大きい場合
        if x1 > img_x:
            # オブジェクトが反転エリアにある場合
            # 幅を引く
            box[0] -= width
        elif x1 < img_x < x1 + width:
            # オブジェクトが境界をまたいでいる場合
            pass
    
    return box

