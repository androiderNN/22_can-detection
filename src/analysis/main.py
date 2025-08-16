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
    args['dataset_path'] = Path(args['dataset_path'])
    args['img_dir'] = args['dataset_path']/'images'/args['img_set']

    # 使用するモデルのパス指定
    args['trial_path'] = Path(args['trial_path'])

    # 保存先のパス設定
    args['save_dir'] = args['trial_path']/args['save_dir']

    return args


def load_model(trial_path: Path) -> YOLO:
    '''
    モデルを読み込む'''
    # best.ptをロードする
    model_path = trial_path/'weights'/'best.pt'
    model = YOLO(model_path)

    return model


def save_predictions(model, dataset_path, save_dir):
    '''
    検出とその結果の保存を行う
    class_id, x, y, w, h, conf形式'''
    img_dir = dataset_path/'images/val'

    os.mkdir(save_dir/'labels')

    images = os.listdir(img_dir)
    for img in images:
        result = model(img_dir/img, max_det=5, verbose=False)[0]

        category = result.boxes.cls.int().tolist()
        coors = result.boxes.xywh.round().int().tolist()
        conf = result.boxes.conf.tolist()

        lines = [[category[i]]+coors[i]+[conf[i]] for i in range(len(category))]
        lines = [[str(i) for i in l] for l in lines]
        lines = [' '.join(l)+'\n' for l in lines]

        with open(save_dir/f'labels/{img.split('.')[0]}.txt', 'w') as f:
            f.writelines(lines)


def main():
    # 設定の読み込み
    args = load_config()

    # 保存先ディレクトリの作成
    save_dir = args['save_dir']

    if os.path.exists(save_dir):
        raise FileExistsError
    else:
        os.makedirs(save_dir)
        os.mkdir(save_dir/'labels')


    # モデルのロード
    model = load_model(args['trial_path'])

    # 予測と保存
    save_predictions(model, args['dataset_path'], args['save_dir'])

    print('prediction finished.')


if __name__ == '__main__':
    main()

