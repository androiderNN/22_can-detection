
def coor_yolo_to_xyxy(shp: list, coor_yolo: list[float]):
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


def coor_xyxy_to_yolo(shp: list, coor_abs: list[float]):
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
