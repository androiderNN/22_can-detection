import yaml
from pathlib import Path
import shutil


def load_paths(yaml_path ='path.yaml'):
    with open(yaml_path, 'b') as f:
        args = yaml.safe_load(f)

    input = Path(args['input'])
    output = Path(args['output'])

    return input, output


def main():
    # パスの設定
    input, output = load_paths()

    # ツリーのコピー
    shutil.copytree(input, output, dirs_exist_ok=False)


if __name__ == '__main__':
    main()



