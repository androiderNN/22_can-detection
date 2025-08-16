
from typing import Tuple
from pathlib import Path
from ultralytics import YOLO
import json

import pandas as pd
from pandas import DataFrame

import fiftyone as fo
from fiftyone.core.dataset import Dataset
from fiftyone import ViewField as F
from fiftyone.utils.eval.coco import COCODetectionResults
from fiftyone.utils.annotations import DrawConfig

import matplotlib.pyplot as plt
import seaborn as sns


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


    # 誤分類のdict化
    wc = dict()

    for truth, pred in wrong_class:
        if truth in wc.keys():
            if pred in wc[truth].keys():
                wc[truth][pred] += 1
            else:
                wc[truth][pred] = 1
        else:
            wc[truth] = {pred: 1}

    return fp, fn, wc


def save_images(dataset: Dataset, img_dir: Path):
    '''
    誤検出された画像を保存する'''
    # fp/fnが存在する画像の抽出
    fp_ids = dataset.filter_labels("predictions", F("eval") == "fp").values("id")
    fn_ids = dataset.filter_labels("ground_truth", F("eval") == "fn").values("id")
    error_ids = set(fp_ids) | set(fn_ids)

    filtered_dataset = dataset.select(error_ids)

    # 保存
    config = DrawConfig(
        {
            'show_all_confidences': True,
            'font_size': 13,
            'per_object_label_colors': True,
            'bbox_alpha': 0.6
        }
    )

    filtered_dataset.draw_labels(img_dir, config=config)


def calc_score_by_iou(dataset: Dataset, classes: list):
    '''
    iou0.50~0.95でスコアを計算する
    とりあえずf1スコアを使用'''
    # 各閾値で結果を取得
    score = {c: dict() for c in classes}

    for i in range(10):
        iou = round(0.5 + i*0.05, 2)

        result = dataset.evaluate_detections(
            'predictions',
            eval_key='eval',
            compute_mAP=True,
            classwise=False,
            iou=iou,
            progress=False
        )

        for c in classes:
            score[c][str(iou)] = result.metrics([c])['fscore']

    return score


def evaluate(model: YOLO, dataset_path: Path, save_dir: Path, split: str ='val'):
    '''
    評価を実行する'''
    print('\nload dataset')
    dataset = load_dataset(model, dataset_path, split)


    # mAP0.50での評価
    print('\nevaluate wrong detection classes')
    results = dataset.evaluate_detections(
        'predictions',
        eval_key='eval',
        compute_mAP=True,
        classwise=False,
        progress=False
    )

    # 各クラスのrecall/precision出力
    report = results.report()
    report = pd.DataFrame(report).T
    report.sort_values(by='f1-score', axis=0, inplace=True)
    report.to_csv(save_dir/'report.csv')

    # 誤検出をクラスごとにカウント
    fp, fn, wrong_class = extract_false(results)

    fp.to_csv(save_dir/'fp_count.csv', index=False)
    fn.to_csv(save_dir/'fn_count.csv', index=False)
    
    with open(save_dir/'wrong_category.json', 'w') as f:
        json.dump(wrong_class, f, indent=2)

    # ラベル付きの画像を保存
    save_images(dataset, save_dir/'images')


    # 閾値0.5~0.95でscore算出
    print('\ncalculating score')
    classes = results.classes.tolist()
    score = calc_score_by_iou(dataset, classes)
    score = pd.DataFrame(score).T

    score.sort_values(by='0.5', inplace=True)
    score.to_csv(save_dir/'f1score.csv')

    # グラフ出力
    plt.figure(figsize=(8, 25))
    sns.heatmap(
        score,
        vmin=0.5,
        cmap='Blues',
        yticklabels=score.index,
        xticklabels=[round(0.5+0.05*i, 2) for i in range(10)],
        annot=False
    )
    plt.savefig(save_dir/'f1score.png', bbox_inches='tight')
