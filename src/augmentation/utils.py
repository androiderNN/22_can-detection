from pathlib import Path


class IncorrectLabelData(Exception):
    '''
    合成結果が不適切なトレーニングデータになる場合の例外'''


def coor_yolo_to_abs(shp: list, coor_yolo: list[float]):
    '''
    YOLOの相対座標を絶対座標に変換する'''
    img_width, img_height = shp

    # オブジェクトサイズの計算
    obj_width = img_width * coor_yolo[2]
    obj_height = img_height * coor_yolo[3]

    # 絶対値に変換
    center_x = img_width * coor_yolo[0]
    center_y = img_height * coor_yolo[1]

    left = center_x - (obj_width/2)
    right = center_x + (obj_width/2)
    up = center_y - (obj_height/2)
    down = center_y + (obj_height/2)

    # 絶対座標の計算
    coor_abs = [left, up, right, down]
    coor_abs = [round(i) for i in coor_abs]

    return coor_abs


def coor_abs_to_yolo(shp: list, coor_abs: list[float]):
    '''
    絶対座標をYOLO形式に変換する'''
    img_width, img_height = shp

    left, up, right, down = coor_abs

    # 中心点の計算
    center_x = (left + right) / (2 * img_width)
    center_y = (up + down) / (2 * img_height)

    # 幅と高さの相対化
    obj_width = (right - left) / img_width
    obj_height = (down - up) / img_height

    coor_yolo = [center_x, center_y, obj_width, obj_height]
    coor_yolo = [round(i, 6) for i in coor_yolo]

    return coor_yolo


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
        self.coor_yolo = coor_yolo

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

