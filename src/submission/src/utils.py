
from typing import Tuple
from numpy import ndarray
import cv2


def calc_iou(bbox_1, bbox_2):
    '''
    IoUを計算する
    bboxesのフォーマット: [x_min, y_min, x_max, y_max]'''

    # 1. 積集合(intersection)の座標を計算
    inter_x1 = max(bbox_1[0], bbox_2[0])
    inter_y1 = max(bbox_1[1], bbox_2[1])
    inter_x2 = min(bbox_1[2], bbox_2[2])
    inter_y2 = min(bbox_1[3], bbox_2[3])

    # 2. 積集合の面積を計算
    # 幅や高さが負の場合は、重なりがないため面積は0
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection_area = inter_width * inter_height

    # 3. 各バウンディングボックスの面積を計算
    bbox_1_area = (bbox_1[2] - bbox_1[0]) * (bbox_1[3] - bbox_1[1])
    bbox_2_area = (bbox_2[2] - bbox_2[0]) * (bbox_2[3] - bbox_2[1])

    # 4. 和集合(union)の面積を計算
    union_area = bbox_1_area + bbox_2_area - intersection_area

    # 5. IoUを計算
    # ゼロ除算を避ける
    if union_area > 0:
        iou = intersection_area / union_area
    else:
        iou = 0

    return iou


def concat_img(img: ndarray) -> Tuple[ndarray, bool]:
    '''
    画像を左右反転させて結合する'''
    # 左右反転
    flipped_img = cv2.flip(img, 1)

    # 縦横比に応じて結合
    if img.shape[0] < img.shape[1]:
        # 画像の横幅が縦幅より大きい場合
        concatted_img = cv2.vconcat([img, flipped_img])
        is_vertical = True    
    else:
        # 画像の縦幅が横幅より大きい場合
        concatted_img = cv2.hconcat([img, flipped_img])
        is_vertical = False
    
    return concatted_img, is_vertical
