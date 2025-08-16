
from typing import Tuple
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
from pandas import DataFrame
import fiftyone as fo
from fiftyone.utils.eval.coco import COCODetectionResults


def load_dataset(model: YOLO, dataset_path: Path, split: str ='val'):
    '''
    元のデータセットをfiftyone形式で読み込む'''
    dataset = fo.Dataset.from_dir(
        dataset_type=fo.types.YOLOv5Dataset,
        dataset_dir=dataset_path,
        yaml_path=dataset_path/'data.yaml',
        split=split
    )

    # 検出
    dataset.apply_model(model, label_field='predictions')

    return dataset


def extract_false(results: COCODetectionResults) -> Tuple[DataFrame, DataFrame, DataFrame]:
    '''
    誤検出をfp, fn, 誤分類に分類し、データフレーム化して返す'''
    ytrue = results.ytrue.tolist()
    ypred = results.ypred.tolist()

    # 誤検出の抽出
    false_dets = [[ytrue[i], ypred[i]] for i in range(len(ytrue))]

    # 誤検出の分類
    fp = list()
    fn = list()
    wrong_class = list()
    
    for det in false_dets:
        if det[0] == '(none)':
            fp.append(det[1])
        elif det[1] == '(none)':
            fn.append(det[0])
        elif det[0] != det[1]:
            wrong_class.append(det)


    # fp/fnのカウント
    fp = {c: fp.count(c) for c in set(fp)}
    fn = {c: fn.count(c) for c in set(fn)}

    # ソート
    fp = sorted(fp.items(), key=lambda x: x[1], reverse=True)
    fn = sorted(fn.items(), key=lambda x: x[1], reverse=True)

    # データフレーム化
    fp = pd.DataFrame(fp, columns=['category', 'num_fp'])
    fn = pd.DataFrame(fn, columns=['category', 'num_fp'])


    # 誤分類のデータフレーム化
    wrong_class = pd.DataFrame(wrong_class, columns=['true', 'pred'])

    return fp, fn, wrong_class


def evaluate(model: YOLO, dataset_path: Path, save_dir: Path, split: str ='val'):
    '''
    評価を実行する'''
    dataset = load_dataset(model, dataset_path, split)


    # 評価
    results = dataset.evaluate_detections(
        'predictions',
        eval_key='eval',
        compute_mAP=True
    )


    # 各クラスのrecall/precision出力
    report = results.report()
    report = pd.DataFrame(report).T
    report.sort_values(by='f1-score', axis=0)
    report.to_csv(save_dir/'report.csv')


    # 誤検出をクラスごとにカウント
    fp, fn, wrong_class = extract_false(results)

    fp.to_csv(save_dir/'fp_count.csv', index=False)
    fn.to_csv(save_dir/'fn_count.csv', index=False)
    wrong_class.to_csv(save_dir/'wrong_category.csv', index=False)




