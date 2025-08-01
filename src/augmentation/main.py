import yaml
from pathlib import Path
import os
import shutil

from cropmix import cropmix
from flip import save_flipped_dataset


def load_config(yaml_path ='config.yaml'):
    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    args['input'] = Path(args['input'])
    args['output'] = Path(args['output'])

    return args


def main():
    # 設定のロード
    args = load_config()
    input, output = args['input'], args['output']


    # 出力ディレクトリの存在可否判定
    if not os.path.exists(input):
        raise FileNotFoundError(f'{input} not found')


    # ディレクトリ構造と設定ファイルのコピー
    if args['use_unaugmented_images']:
        # augmentationを適用しない画像も使用する場合
        shutil.copytree(input, output, dirs_exist_ok=False)
    else:
        os.mkdir(args['output'])
        os.makedirs(args['output']/'images/train')
        os.makedirs(args['output']/'images/vel')
        os.makedirs(args['output']/'labels/train')
        os.makedirs(args['output']/'labels/val')

        shutil.copy(
            src=args['input']/'data.yaml',
            dst=args['output']/'data.yaml'
        )


    # yamlファイル中のパス変更
    with open(output/'data.yaml', 'r') as f:
        config = yaml.safe_load(f)

    config['path'] = str(output)

    with open(output/'data.yaml', 'w') as f:
        yaml.safe_dump(config, f)


    # cropmix
    if args['cropmix']:
        cropmix(args['num_cropmix'])


    # flip
    if args['flip']:
        save_flipped_dataset(output)


    print('dataset saved.')


if __name__ == '__main__':
    main()

