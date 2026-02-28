from jiwer import cer


def calculate_cer(gt, pred):

    error = cer(gt, pred)

    return error