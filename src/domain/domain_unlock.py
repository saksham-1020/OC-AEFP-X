import numpy as np

def final_decision(error, fei, threshold, shift_score, shift_th):
    if error > threshold and fei > threshold:
        return "FAILURE_ALERT"
    elif shift_score > shift_th and fei < threshold:
        return "UNLOCK_NEW_DOMAIN"
    else:
        return "NORMAL"
