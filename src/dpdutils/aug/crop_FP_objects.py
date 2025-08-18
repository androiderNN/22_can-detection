
import os
from pathlib import Path
from ultralytics import YOLO
from PIL import Image


def detect_objects(model: YOLO, img: Image, **kwargs) -> list[list]:
    '''
    YOLOモデルで物体を検出し、座標のリストを返す'''
    # 検出
    dets = model(
        img,
        verbose=False,
        **kwargs
    )

    dets = dets[0]
    boxes = dets.cpu().numpy().boxes.xywh

    # 座標の変換
    coors = list()

    for b in boxes:
        if b[2] < 30 or b[3] < 60 or b[3] < 1.2*b[2]:
            continue

        b[0] -= b[2] * 0.5
        b[1] -= b[3] * 0.5
        b[2] += b[0]
        b[3] += b[1]

        b = b.round(0).astype(int).tolist()
        coors.append(b)
    
    return coors


def crop_objects(img_dir, save_dir, model_path, **kwargs):
    '''
    img_dirの画像から物体を検出し、save_dirに保存する
    陰性画像の水増し用'''
    # パスの設定
    img_dir = Path(img_dir)
    save_dir = Path(save_dir)

    if not os.path.exists(save_dir):
        os.mkdir(save_dir)

    # モデルのロード
    model = YOLO(model_path)


    # 画像ファイルごとに検出・クロップ
    img_names = [i for i in os.listdir(img_dir) if i[-4:] in ['.jpg', 'jpeg', '.png']]
    n = len(img_names)
    c = 0

    for i, img_name in enumerate(img_names):
        # 画像読み込み
        img_path = img_dir/img_name
        img = Image.open(img_path)

        # 検出
        objects = detect_objects(model, img, **kwargs)

        # クロップと保存
        for j, coor in enumerate(objects):
            obj_img = img.crop(coor)
            obj_img.save(save_dir/f'{img_path.stem}_{j}.jpg')

            c += 1

        # 進捗出力
        if i % (n//10) == 0:
            print(f'processed {i} images')


    # 枚数出力
    print('finished cropping')
    print(f'{n} images processed')
    print(f'{c} objects detected')
