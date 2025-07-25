import os
from datetime import datetime
from ultralytics import YOLO
import torch

def get_args():
    pass

def main():
    '''
    YOLOv8モデルの学習を実行するメイン関数。コマンドライン引数から設定を読み込む
    '''
    args = get_args()

    # デバイスの決定 (指定がなければ自動検出)
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # モデルのロード
    model = YOLO(args.model)

    # モデルの学習
    # project: 結果を保存する親ディレクトリ
    # name: 今回の学習実行に固有のディレクトリ名 (モデル名とタイムスタンプで自動生成)
    run_name = f'{datetime.now().strftime('%m%d_%H%M%S')}_{os.path.splitext(os.path.basename(args.model))[0]}'

    results = model.train(
        data=args.config,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.output,
        name=run_name,
        device=device
    )

    print('Training finished.')
    print(f'Results saved to: {results.save_dir}')
    print(f'Best model is at: {os.path.join(results.save_dir, 'weights/best.pt')}')

if __name__ == '__main__':
    main()