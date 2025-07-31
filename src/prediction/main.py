import yaml
import os
from pathlib import Path
from numpy import ndarray
import cv2
from ultralytics import YOLO


def load_config() -> dict:
    '''
    path.yamlからパスを読み込む'''
    with open('config.yaml', 'r') as f:
        args = yaml.safe_load(f)

    # データセットのパス指定
    args['dataset_path'] = Path(args['dataset_path'])/'images'/args['img_set']

    # 使用するモデルのパス指定
    trial_path = os.path.join(args['runs_path'], args['trial_name'])
    args['trial_path'] = Path(trial_path)

    return args


def load_model(trial_path: Path) -> YOLO:
    '''
    モデルを読み込む'''
    # best.ptをロードする
    model_path = trial_path/'weights'/'best.pt'
    model = YOLO(model_path)

    return model


def get_image_names(dataset_path: Path) -> list:
    '''
    画像名のリストを返す'''
    pass


def predict_and_save(model: YOLO, img: Path, name: str =None) -> None:
    '''
    予測と結果の保存をおこなう'''
    # 予測
    _ = model(
        source=img,
        max_det=5,
        save=True,
        save_txt=True,
        save_conf=True,
        name=name
    )


def main():
    # 設定の読み込み
    args = load_config()

    # モデルのロード
    model = load_model(args['trial_path'])

    # 予測と保存
    img_names = [i for i in os.listdir(args['dataset_path']) if i.endswith('.jpg')]

    for img_name in img_names:
        img_path = args['dataset_path']/img_name
        predict_and_save(model, img_path, name=args['dir_name'])


if __name__ == '__main__':
    main()

