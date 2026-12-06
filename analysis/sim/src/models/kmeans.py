"""K-means 군집에 Train 다수 라벨을 대응시켜 분류에 사용합니다."""
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class KMeansClassifier(ClassifierMixin, BaseEstimator):
    """군집 중심과 군집→클래스 대응을 모두 fit()의 데이터에서만 학습합니다.

    군집 번호 자체는 성공·실패 라벨이 아닙니다. 빈 군집은 Train 전체 다수 클래스로
    처리합니다. 군집 내 동률이면 전체 다수 클래스를 우선하고, 그것도 후보에 없으면
    np.unique 순서의 첫 클래스를 선택합니다. 전체 동률도 같은 순서로 처리합니다.
    """

    def __init__(self, n_clusters=2, n_init=10, max_iter=300, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.n_features_in_ = X.shape[1]
        check_classification_targets(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        global_counts = np.bincount(encoded, minlength=len(self.classes_))
        global_majority = int(global_counts.argmax())
        # sklearn supports both integer and string n_init values.
        parameters: dict[str, Any] = {
            "n_clusters": self.n_clusters, "n_init": self.n_init,
            "max_iter": self.max_iter, "tol": self.tol, "random_state": self.random_state,
        }
        self.kmeans_ = KMeans(**parameters)
        clusters = self.kmeans_.fit_predict(X)
        self.cluster_class_counts_ = np.zeros((self.n_clusters, len(self.classes_)), dtype=int)
        self.cluster_classes_ = np.empty(self.n_clusters, dtype=self.classes_.dtype)
        for cluster in range(self.n_clusters):
            counts = np.bincount(encoded[clusters == cluster], minlength=len(self.classes_))
            self.cluster_class_counts_[cluster] = counts
            if counts.sum() == 0:
                winner = global_majority
            else:
                tied = np.flatnonzero(counts == counts.max())
                winner = global_majority if global_majority in tied else int(tied[0])
            self.cluster_classes_[cluster] = self.classes_[winner]
        return self

    def predict(self, X):
        check_is_fitted(self, ['kmeans_', 'cluster_classes_', 'classes_'])
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"입력 특징 수는 학습 때와 같아야 합니다: "
                f"학습={self.n_features_in_}, 예측={X.shape[1]}"
            )
        return self.cluster_classes_[self.kmeans_.predict(X)]


def create_kmeans(**parameters):
    return KMeansClassifier(**parameters)
