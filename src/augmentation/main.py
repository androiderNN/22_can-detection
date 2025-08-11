import yaml
from pathlib import Path
import os
import shutil
import random

from src.augmentations import randomhide, cropmix, dropout, add_obj_on_background


def load_config(yaml_path ='config.yaml'):
    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    args['input'] = Path(args['input'])
    args['output'] = Path(args['output'])

    return args


def make_tree(input: Path, output: Path, use_unaugmented_images: bool, num_nuaugmented_images: int):
    '''
    ツリー作成とオーグメンテーション未適用データのコピー、data.yamlの作成を行う'''
    # ディレクトリ作成
    os.mkdir(output)

    os.makedirs(output/'images/train')
    os.makedirs(output/'labels/train')
    os.makedirs(output/'images/val')
    os.makedirs(output/'labels/val')


    # 元画像のコピー
    if use_unaugmented_images:
        # augmentationを適用しない画像も使用する場合
        for train_set in ['train', 'val']:
            files = [f[:-4] for f in os.listdir(input/'images'/train_set) if f[-4:] == '.jpg']
            random.shuffle(files)


            # 枚数決定
            if train_set == 'train':
                n_unaug = num_nuaugmented_images
            else:
                n_unaug = num_nuaugmented_images // 10

            n_unaug = min(n_unaug, len(files))


            # 画像とラベルのコピー
            for i in range(n_unaug):
                f = files[i]
                shutil.copy(input/'images'/train_set/f'{f}.jpg', output/'images'/train_set/f'{f}.jpg')
                shutil.copy(input/'labels'/train_set/f'{f}.txt', output/'labels'/train_set/f'{f}.txt')


    # data.yamlコピー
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


def main():
    # 設定のロード
    args = load_config()
    input, output = args['input'], args['output']


    # 出力ディレクトリの存在可否判定
    if not os.path.exists(input):
        raise FileNotFoundError(f'{input} not found')


    # ツリーのコピー
    make_tree(input, output, args['use_unaugmented'], args['num_unaugmented'])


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


    # addobj
    if args['addobj']:
        add_obj_on_background(
            bg_img_dir=Path(args['background_image_dir']),
            obj_img_dir=Path(args['cropped_object_dir']),
            dataset_dir=output,
            n_addobj=args['num_addobj'],
            n_obj=args['n_addobj_obj']
        )

        print('addobj finished')


    # dropout
    if args['dropout']:
        dropout(output)
        print('\ndropout finished')


    print('\ndataset saved.')


if __name__ == '__main__':
    main()

