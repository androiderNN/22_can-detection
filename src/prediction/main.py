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


def get_image_names(dataset_path) -> list:
    '''
    画像名のリストを返す'''
    pass


def predict(img: ndarray) -> ndarray:
    '''
    画像を渡すと予測結果を返す'''
    pass


def main():
    # パスの読み込み
    dataset_path, trial_path = load_path()


if __name__ == '__main__':
    main()

