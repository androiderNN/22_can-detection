import yaml
from pathlib import Path
import os
import shutil

from randomhide import randomhide
from cropmix import cropmix
from flip import flip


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
        os.mkdir(output)
        os.makedirs(output/'images/train')
        os.makedirs(output/'labels/train')

        # バリデーションデータのコピー
        # shutil.copytree(input/'images/val', output/'images/val')
        # shutil.copytree(input/'labels/val', output/'labels/val')
        os.makedirs(output/'images/val')
        os.makedirs(output/'labels/val')

        shutil.copy(
            src=input/'data.yaml',
            dst=output/'data.yaml'
        )


    # yamlファイル中のパス変更
    with open(output/'data.yaml', 'r') as f:
        config = yaml.safe_load(f)

    config['path'] = str(output)

    with open(output/'data.yaml', 'w') as f:
        yaml.safe_dump(config, f)


    # randomhide
    if args['randomhide']:
        randomhide(
            input=input,
            output=output,
            num_randomhide=args['num_randomhide'],
            n_rndhide_obj=args['n_rndhide_obj']
        )


    # cropmix
    if args['cropmix']:
        cropmix(
            input=input,
            output=output,
            num_cropmix=args['num_cropmix'],
            n_crpmx_obj=args['n_crpmx_obj']
        )

        print('cropmix finished')


    # flip
    if args['flip']:
        flip(output)
        print('flip finished')


    print('\ndataset saved.')


if __name__ == '__main__':
    main()

