
def detect_large_occulusion(down_obj_coor: list[int], up_obj_coor: list[int], width_thresh: float =0.9, iou_thresh: float =0.5) -> bool:
    '''
    貼り付けによってオブジェクトがどの程度隠れるかを判定する
    Trueを返すのは以下の場合
        2頂点が隠れる
        幅/高さの9割以上が隠れる
        面積の5割以上が隠れる'''
    u_x1, u_y1, u_x2, u_y2 = up_obj_coor
    d_x1, d_y1, d_x2, d_y2 = down_obj_coor


    # 重なりがまったくない場合
    if u_x1 >= d_x2 or u_x2 <= d_x1 or u_y1 >= d_y2 or u_y2 <= d_y1:
        return False


    # 頂点数の判定
    # 下側オブジェクトの頂点座標
    vertices = [[d_x1, d_y1], [d_x1, d_y2], [d_x2, d_y1], [d_x2, d_y2]]

    # 各頂点が上側オブジェクト領域に入っているか
    vertices = [u_x1 <= v[0] <= u_x2 and u_y1 <= v[1] <= u_y2 for v in vertices]
    vertices = sum(vertices)

    if vertices >= 2:
        # 2頂点以上が内包されている場合
        return True


    # 幅/高さの判定
    cover_rate = list()
    width = d_x2 - d_x1
    height = d_y2 - d_y1

    if d_x1 < u_x1 < d_x2:
        # 上側オブジェクトの左辺が重なっている場合
        cover_rate.append((d_x2-u_x1)/width)

    if d_x1 < u_x2 < d_x2:
        # 上側オブジェクトの右辺が重なっている場合
        cover_rate.append((u_x2-d_x1)/width)

    if d_y1 < u_y1 < d_y2:
        # 上側オブジェクトの上辺が重なっている場合
        cover_rate.append((d_y2-u_y1)/height)

    if d_y1 < u_y2 < d_y2:
        # 上側オブジェクトの下辺が重なっている場合
        cover_rate.append((u_y2-d_y1)/height)

    # 判定
    # cover_rateには左右と上下の隠蔽率2数値が入っている
    if max(cover_rate) >= width_thresh:
        return True
    
    if cover_rate[0] * cover_rate[1] > iou_thresh:
        return True


    return False
