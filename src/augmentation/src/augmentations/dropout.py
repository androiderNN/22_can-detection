import os
from pathlib import Path
import cv2
import albumentations as albu


def dropout_image(img_path: Path, min_num_holes: int =20, max_num_holes: int =30):
    '''
    albumentationsのCoarseDropoutを適用して上書きする'''
    # 画像読み込み
    img = cv2.imread(img_path)

    # Dropout適用
    img = albu.CoarseDropout(
        num_holes_range=[min_num_holes, max_num_holes],
        hole_height_range=(0.05, 0.1),
        hole_width_range=(0.05, 0.1),
        p=1
    )(image=img)['image']

    # 保存
    cv2.imwrite(img_path, img)


def dropout(dataset_path: Path, min_num_holes: int, max_num_holes: int):
    '''
    dataset_path中のファイルにDropoutを適用する'''
    for train_set in ['train', 'val']:
        img_dir = dataset_path/'images'/train_set

        images = [i for i in os.listdir(img_dir) if i[-4:] == '.jpg']

        for image in images:
            dropout_image(img_dir/image, min_num_holes, max_num_holes)

