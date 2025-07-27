import os
import yaml
from datetime import datetime
from ultralytics import YOLO
import torch


def get_args():
    with open('config.yaml', 'r') as f:
        args = yaml.safe_load(f)

    return args


def main():
    '''
    YOLOの学習を実行するメイン関数
    '''
    # 学習設定
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = f'{datetime.now().strftime('%m%d_%H%M%S')}_{os.path.basename(args['model'])}'

    print('run_name:', run_name)
    print('args:', args)

    # モデルのロード
    model = YOLO(args['model'])

    # モデルの学習
    results = model.train(
        resume=args['resume'],
        data=args['data'],
        pretrained=args['pretrained'],
        imgsz=args['imgsz'],
        epochs=args['epochs'],
        batch=args['batch'],
        project=args['project'],
        name=run_name,
        device=device
    )

    print('Training finished.')


if __name__ == '__main__':
    main()
