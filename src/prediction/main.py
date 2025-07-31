import yaml
import os
from pathlib import Path
from numpy import ndarray
import cv2
from ultralytics import YOLO


def load_path() -> Path:
    '''
    path.yamlからパスを読み込む'''
    with open('path.yaml', 'r') as f:
        path = yaml.safe_load(f)

    dataset_path = Path(path['dataset_path'])

    trial_path = os.path.join(path['runs_path'], path['trial_name'])
    trial_path = Path(trial_path)

    return dataset_path, trial_path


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
    # パスの読み込み
    dataset_path, trial_path = load_path()

    # モデルのロード
    model = load_model(trial_path)

    # 画像の読み込み

    # 予測


if __name__ == '__main__':
    main()

