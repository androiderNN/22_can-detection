from pathlib import Path
import os


def extract_labels(dataset_dir, input_csv_name, output_csv_name):
    '''
    ラベルが入ったcsvが大きすぎるので必要なラベルのみを抽出して保存する'''
    dataset_dir = Path(dataset_dir)

    img_dirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(dataset_dir/d)]
    img_ids = set()

    for img_dir in img_dirs:
        # img_dir配下の画像のidを取得し追加する
        img_names = [f[:-4] for f in os.listdir(dataset_dir/img_dir/'images') if f[-4:] == '.jpg']
        img_ids = img_ids.union(img_names)


    # 元のcsvから必要な列のみ抽出する
    write_lines = list()

    with open(dataset_dir/input_csv_name, 'r') as f:
        write_lines.append(f.readline())

        for l in f:
            # 1要素目のidを取得
            id = l.split(',')[0]

            if id in img_ids:
                write_lines.append(l)
                img_ids.remove(id)

                # 画像リストが空になった場合
                if len(img_ids) == 0:
                    break

    # 書き込み
    with open(dataset_dir/output_csv_name, 'w') as f:
        f.writelines(write_lines)


    print('labels extracted')
