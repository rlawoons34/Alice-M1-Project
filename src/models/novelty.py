"""성공 동작 분포 기준 novelty 품질 점수 (2026-12-11, 품질 점수 B안). 실패 라벨을 쓰지 않는다.
fit(X_success): 열마다 성공의 평균·표준편차로 표준화 → (k가 있으면) PCA k성분 → Ledoit-Wolf 공분산.
score(X): 마할라노비스 d² → 100 × (학습 성공 중 d² ≥ 이 값인 비율). 0 = 모든 학습 성공보다 벗어남, 100 = 가장 전형적."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


class NoveltyScorer:
    def __init__(self, k=None):
        self.k = k

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd < 1e-9, 1.0, sd)
        Z = (X - self.mu) / self.sd
        if self.k:
            self.pca = PCA(n_components=min(self.k, len(X) - 1), random_state=0).fit(Z)
            Z = self.pca.transform(Z)
        self.cov = LedoitWolf().fit(Z)
        self.d2_train = np.sort(self.d2(X))
        return self

    def d2(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        if self.k:
            Z = self.pca.transform(Z)
        return self.cov.mahalanobis(Z)

    def score(self, X):
        d = self.d2(X)
        return 100.0 * np.array([np.mean(self.d2_train >= v) for v in d])


