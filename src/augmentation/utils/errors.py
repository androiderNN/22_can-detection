
class InvalidLabelDataError(Exception):
    '''
    合成結果が不適切なトレーニングデータになる場合の例外'''


class LargeOcculusionError(Exception):
    '''
    オブジェクトの重なりが大きい場合のエラー'''
    pass
