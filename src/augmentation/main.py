import yaml
from pathlib import Path
import os
import shutil
import random

from src.augmentations import randomhide, cropmix, make_occulusion, dropout

YAML_PATH = 'config.yaml'


def load_config(yaml_path=YAML_PATH):
    with open(yaml_path, 'r') as f:
        args = yaml.safe_load(f)

    return args


def make_tree(input_dataset: Path, output_dataset: Path, use_unaugmented_images: bool, num_nuaugmented_images: int):
    '''
    ツリー作成とオーグメンテーション未適用データのコピー、data.yamlの作成を行う'''
    # ディレクトリ作成
    os.mkdir(output_dataset)

    os.makedirs(output_dataset/'images/train')
    os.makedirs(output_dataset/'labels/train')
    os.makedirs(output_dataset/'images/val')
    os.makedirs(output_dataset/'labels/val')


    # 元画像のコピー
    if use_unaugmented_images:
        # augmentationを適用しない画像も使用する場合
        for train_set in ['train', 'val']:
            files = [f[:-4] for f in os.listdir(input_dataset/'images'/train_set) if f[-4:] == '.jpg']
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
                shutil.copy(input_dataset/'images'/train_set/f'{f}.jpg', output_dataset/'images'/train_set/f'{f}.jpg')
                shutil.copy(input_dataset/'labels'/train_set/f'{f}.txt', output_dataset/'labels'/train_set/f'{f}.txt')


    # data.yamlコピー
    shutil.copy(
        src=input_dataset/'data.yaml',
        dst=output_dataset/'data.yaml'
    )

    # yamlファイル中のパス変更
    with open(output_dataset/'data.yaml', 'r') as f:
        config = yaml.safe_load(f)

    config['path'] = str(output_dataset)

    with open(output_dataset/'data.yaml', 'w') as f:
        yaml.safe_dump(config, f)


    # config.yamlコピー
    shutil.copy(
        src=YAML_PATH,
        dst=output_dataset/'config.yaml'
    )


def main():
    # 設定のロード
    args = load_config()

    paths = args['paths']
    args_unaugmented = args['unaugmented']
    args_randomhide = args['randomhide']
    args_cropmix = args['cropmix']
    args_occulusion = args['occulusion']
    args_dropout = args['dropout']
    args_tinyobject = args['tinyobject']

    random_state = args['random_state']


    # パス設定
    input_dataset, output_dataset = Path(paths['input_dataset']), Path(paths['output_dataset'])
    background_image_dir = Path(paths['background_image_dir'])
    positive_object_dir = Path(paths['positive_object_dir'])
    negative_object_dir = Path(paths['negative_object_dir'])

    # 出力ディレクトリの存在可否判定
    if not os.path.exists(input_dataset):
        raise FileNotFoundError(f'{input_dataset} not found')


    # ツリーのコピー
    make_tree(input_dataset, output_dataset, args_unaugmented['use_unaugmented'], args_unaugmented['num'])


    # randomhide
    if args_randomhide['randomhide']:
        randomhide(
            input_dataset=input_dataset,
            output_dataset=output_dataset,
            num_randomhide=args_randomhide['num'],
            n_rndhide_obj=args_randomhide['n_obj']
        )


    # cropmix
    if args_cropmix['cropmix']:
        cropmix(
            input_dataset_dir=input_dataset,
            output_dataset_dir=output_dataset,
            neg_bg_img_dir=background_image_dir,
            pos_obj_img_dir=positive_object_dir,
            neg_obj_img_dir=negative_object_dir,
            num_cropmix=args_cropmix['num'],
            max_obj_num=args_cropmix['max_obj_num'],
            pos_bg_rate=args_cropmix['pos_bg_rate'],
            pos_obj_rate=args_cropmix['pos_obj_rate'],
            shuffle_color=args_cropmix['shuffle_color'],
            random_state=random_state
        )

        print('cropmix finished')


    # occulusion
    if args_occulusion['occulusion']:
        make_occulusion(
            input_dataset=input_dataset,
            output_dataset=output_dataset,
            pos_obj_img_dir=positive_object_dir,
            neg_obj_img_dir=negative_object_dir,
            num_occulude=args_occulusion['num'],
            n_occulude_obj=args_occulusion['n_obj'],
            pos_obj_rate=args_occulusion['pos_obj_rate'],
            shuffle_color=args_cropmix['shuffle_color'],
            random_state=random_state
        )

        print('make_occulusion finished')


    # dropout
    if args_dropout['dropout']:
        dropout(
            output_dataset,
            min_num_holes=args_dropout['min_num_holes'],
            max_num_holes=args_dropout['max_num_holes']
        )
        print('\ndropout finished')


    # create small objects
    if args_tinyobject['tinyobject']:
        cropmix(
            input_dataset_dir=input_dataset,
            output_dataset_dir=output_dataset,
            neg_bg_img_dir=background_image_dir,
            pos_obj_img_dir=positive_object_dir,
            neg_obj_img_dir=negative_object_dir,
            num_cropmix=args_tinyobject['num'],
            max_obj_num=args_tinyobject['max_obj_num'],
            pos_bg_rate=args_tinyobject['pos_bg_rate'],
            pos_obj_rate=args_tinyobject['pos_obj_rate'],
            shrink_obj=True,
            shuffle_color=args_tinyobject['shuffle_color'],
            aug_name='tinyobj',
            random_state=random_state
        )

        print('small objects created')


    print('\ndataset saved.')


if __name__ == '__main__':
    main()

