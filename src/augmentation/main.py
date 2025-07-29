import yaml
from pathlib import Path
import os
import shutil

from flip import save_flipped_dataset


def load_paths(yaml_path ='path.yaml'):
    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    input = Path(args['input'])
    output = Path(args['output'])

    return input, output


def main():
    # パスの設定
    input, output = load_paths()

    if not os.path.exists(input):
        raise FileNotFoundError(f'{input} not found')

    # ツリーのコピー
    shutil.copytree(input, output, dirs_exist_ok=False)

    # 反転
    save_flipped_dataset(output)

    print('dataset saved.')


if __name__ == '__main__':
    main()

