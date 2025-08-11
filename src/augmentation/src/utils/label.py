from pathlib import Path

from .coordinate_transform import coor_yolo_to_abs


class InvalidLabelData(Exception):
    '''
    合成結果が不適切なトレーニングデータになる場合の例外'''


class Label:
    '''
    オブジェクト1つ分のアノテーションを表すカスタムクラス'''
    shape: tuple
    class_id: int
    size: tuple
    coor_yolo: list[float]
    coor_abs: list[float]

    def __init__(self, shape, class_id, coor_yolo):
        self.shape = shape
        self.class_id = class_id
        self.coor_yolo = list(coor_yolo)

        # サイズの算出
        self.size = (int(shape[0] * coor_yolo[2]), int(shape[1] * coor_yolo[3]))

        # 座標の変換
        self.coor_abs = coor_yolo_to_abs(shape, coor_yolo)

    def make_writable_format(self):
        l = [self.class_id] + self.coor_yolo
        l = [str(i) for i in l]
        l = ' '.join(l) + '\n'
        return l


def load_label(img_shape: tuple, label_path: Path) -> list[Label]:
    '''
    指定されたラベルをロードして返す'''
    with open(label_path, 'r') as f:
        labels = f.readlines()

    labels = [l.replace('\n', '').split() for l in labels]

    # labelに変換
    labels = [Label(img_shape, int(l[0]), [float(i) for i in l[1:]]) for l in labels]
    return labels

