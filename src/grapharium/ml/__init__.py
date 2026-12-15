"""
ML training: confusion matrix, ROC-AUC, feature importance, clusters...

They reuse the generic charts; scikit-learn is optional (pip install grapharium[ml]) and is
imported inside the function.
"""

from grapharium.ml.cluster import cluster_chart
from grapharium.ml.confusion_matrix import confusion_matrix_chart
from grapharium.ml.feature_importance import feature_importance_chart
from grapharium.ml.learning_curve import learning_curve_chart
from grapharium.ml.pca_variance import pca_variance_chart
from grapharium.ml.precision_recall import precision_recall_chart
from grapharium.ml.prediction_error import prediction_error_chart
from grapharium.ml.roc_curve import roc_curve_chart

__all__ = ["cluster_chart", "confusion_matrix_chart", "feature_importance_chart",
           "learning_curve_chart", "pca_variance_chart", "precision_recall_chart",
           "prediction_error_chart", "roc_curve_chart"]
