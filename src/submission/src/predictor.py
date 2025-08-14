import os
import platform


import torch
import numpy as np
from ultralytics import YOLO


def get_device(use_multi_gpus: bool = True):
    if torch.cuda.is_available():
        if use_multi_gpus:
            device = list(range(torch.cuda.device_count()))
        else:
            device = [0,]
    else:
        device = 'cpu'

    return device


class Predictor(object):
    @classmethod
    def get_model(cls, model_path):
        '''
        モデルロード'''
        model_path = os.path.join(model_path, "best.pt")
        cls.model = YOLO(model_path)
        cls.device = get_device()
        return True

    @classmethod
    def predict(cls, input):
        '''
        予測を行う'''
        results = cls.model.predict(
            source=input, 
            imgsz=640,
            max_det=5,  # Limit to 5 detections.
            save=False,
            device=cls.device,
            verbose=False
        )

        result = results[0]
        boxes = result.cpu().numpy().boxes.xywh
        confs = result.cpu().numpy().boxes.conf
        categories = result.cpu().numpy().boxes.cls


        # 出力形式への変換
        predict_list = []
        for category_id, box, score in zip(categories, boxes, confs):
            # xywh is given as center_x, center_y -> transform to top-left.
            box[0] -= box[2] * 0.5
            box[1] -= box[3] * 0.5
            box = box.round(0).astype(int)

            predict_list.append({
                "category_id": int(category_id + 1),
                "bbox": box.tolist(),
                "score": float(score)
            })

        return predict_list
