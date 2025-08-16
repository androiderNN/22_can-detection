
import os
import yaml


with open('../../dataset/dataset_ultralytics_random/data.yaml') as f:
    dic = yaml.safe_load(f)

print(dic)

CID_TO_CATEGORY = dic['names']
CATEGORY_TO_CID = {i[1]: i[0] for i in CID_TO_CATEGORY.items()}


def classid_to_category(cid: int) -> str:
    '''
    オブジェクトのクラスidからカテゴリ名を引く'''
    return CID_TO_CATEGORY[cid]


def category_to_classid(category: str) -> int:
    return CATEGORY_TO_CID[category]
