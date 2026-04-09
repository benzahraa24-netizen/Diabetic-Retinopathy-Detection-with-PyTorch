import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_auc_score, roc_curve

def quadratic_kappa(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")
