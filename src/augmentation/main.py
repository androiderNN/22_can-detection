import yaml
from pathlib import Path
import os
import shutil

from flip import save_flipped_dataset


def load_config(yaml_path ='config.yaml'):
    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    return args


def main():
    # パスの設定
    args = load_config()
    input, output = args['input'], args['output']

    if not os.path.exists(input):
        raise FileNotFoundError(f'{input} not found')

    # ツリーのコピー
    shutil.copytree(input, output, dirs_exist_ok=False)

    # yamlファイル中のパス変更
    with open(output/'data.yaml', 'r') as f:
        config = yaml.safe_load(f)

    config['path'] = str(output)

    with open(output/'data.yaml', 'w') as f:
        yaml.safe_dump(config, f)

    # 反転
    save_flipped_dataset(output)

    print('dataset saved.')


if __name__ == '__main__':
    main()

