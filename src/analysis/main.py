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


def predict_and_save(model: YOLO, img: Path, save_dir: Path) -> None:
    '''
    予測と結果の保存をおこなう'''
    img_name = img.stem

    # 予測
    result = model(
        source=img,
        max_det=5,
    )

    # 結果の保存
    result[0].save(filename=save_dir/'images'/f'{img_name}.jpg')

    result[0].save_txt(
        save_dir/'labels'/f'{img_name}.txt',
        save_conf=True
    )


def main():
    # 設定の読み込み
    args = load_config()

    # 保存先ディレクトリの作成
    dirname = args['dir_name']

    if dirname == '' or dirname is None:
        save_dir = args['trial_path']/'detect'
    else:
        save_dir = args['trial_path']/'detect'/dirname

    if os.path.exists(save_dir):
        raise FileExistsError
    else:
        os.makedirs(save_dir)
        os.mkdir(save_dir/'images')
        os.mkdir(save_dir/'labels')


    # モデルのロード
    model = load_model(args['trial_path'])

    # 予測と保存
    img_names = [i for i in os.listdir(args['dataset_path']) if i.endswith('.jpg')]

    for img_name in img_names:
        img_path = args['dataset_path']/img_name
        predict_and_save(model, img_path, save_dir)

    print('prediction finished.')


if __name__ == '__main__':
    main()

