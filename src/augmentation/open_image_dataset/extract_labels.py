from pathlib import Path
import os
import pandas as pd


def extract_labels(oi_dir: Path, input_csv_name: str, output_csv_name: str):
    '''
    ラベルが入ったcsvが大きすぎるので必要なラベルのみを抽出して保存する'''
    # 画像名をリストアップ
    det_dir = oi_dir/'detection'
    img_ids = set([f[:-4] for f in os.listdir(det_dir/'images') if f[-4:] == '.jpg'])


    # 元のcsvから必要な列のみ抽出する
    write_lines = list()

    with open(det_dir/input_csv_name, 'r') as f:
        write_lines.append(f.readline())

        for l in f:
            # 1要素目のidを取得
            id = l.split(',')[0]

            if id in img_ids:
                write_lines.append(l)


    # 書き込み
    with open(det_dir/output_csv_name, 'w') as f:
        f.writelines(write_lines)

    print('labels extracted')
