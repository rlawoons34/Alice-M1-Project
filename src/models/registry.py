"""모델 이름 → sklearn Pipeline(StandardScaler → 모델). 스케일링은 항상 Pipeline 안(=fold 안)에서 한다.
JSON 예: {"key": "...", "name": "rbf_svm", "parameters": {...}, "grid": {...}, "inner_cv": 4}
grid가 있으면 GridSearchCV로 감싸서, 외부 fold의 학습 부분에서만 하이퍼파라미터를 고른다(중첩 CV)."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _class_weight(v):
    if isinstance(v, dict):
        return {int(k): float(w) for k, w in v.items()}
    return v


def _logistic_regression(p):
    return LogisticRegression(penalty=p.get("penalty", "l2"), C=float(p.get("C", 1.0)),
                              class_weight=_class_weight(p.get("class_weight")),
                              max_iter=int(p.get("max_iter", 1000)), solver=p.get("solver", "lbfgs"))


def _rbf_svm(p):
    return SVC(kernel="rbf", C=float(p.get("C", 1.0)), gamma=p.get("gamma", "scale"),
               class_weight=_class_weight(p.get("class_weight")))


def _shrinkage_lda(p):
    """축소 LDA. 클래스 공분산을 공유하고 Ledoit-Wolf 축소(shrinkage="auto")로 표본이 적을 때 공분산 추정을 안정시킨다.
    StandardScaler 뒤에 오므로 coef_는 표준화 계수다."""
    priors = p.get("priors", [0.5, 0.5])
    return LinearDiscriminantAnalysis(solver=p.get("solver", "lsqr"), shrinkage=p.get("shrinkage", "auto"),
                                      priors=None if priors is None else [float(x) for x in priors])


def _priors(p):
    priors = p.get("priors", [0.5, 0.5])
    return None if priors is None else [float(x) for x in priors]


def _reg_qda(p):
    """정규화 QDA. 클래스마다 공분산을 따로 두고, reg_param으로 공분산을 단위행렬 쪽으로 줄여 표본이 적을 때 안정시킨다.
    reg_param 탐색 범위는 실험 JSON의 grid에서 준다. decision_function이 있으므로 점수 = decision, 임계값 = decision 0."""
    return QuadraticDiscriminantAnalysis(priors=_priors(p), reg_param=float(p.get("reg_param", 0.0)))


def _gaussian_nb(p):
    """가우시안 나이브 베이즈. 클래스별로 특징마다 독립인 정규분포를 가정한다. decision_function이 없어 점수 = P(성공)."""
    return GaussianNB(priors=_priors(p), var_smoothing=float(p.get("var_smoothing", 1e-9)))


def _forest_kwargs(p):
    return dict(n_estimators=int(p.get("n_estimators", 300)), max_features=p.get("max_features", "sqrt"),
                class_weight=_class_weight(p.get("class_weight", "balanced_subsample")),
                random_state=int(p.get("random_state", 0)), n_jobs=int(p.get("n_jobs", 2)))


def _random_forest(p):
    """랜덤 포레스트. 점수 = 나무 확률 평균 P(성공), 임계값 = predict(평균 확률이 큰 쪽 = 0.5)."""
    return RandomForestClassifier(**_forest_kwargs(p))


def _extra_trees(p):
    """엑스트라 트리. 분할 기준값까지 무작위로 뽑는 숲. 점수·임계값은 랜덤 포레스트와 같다."""
    return ExtraTreesClassifier(**_forest_kwargs(p))


def _decision_tree(p):
    """결정 트리(exp09). 깊이·잎 크기를 작게 묶어 사람이 읽을 수 있는 규칙으로 만든다. 점수 = 잎의 P(성공)(class_weight 반영),
    임계값 = predict(0.5). StandardScaler 뒤에 오므로 분기 기준값은 표준화 단위다 → nested.tree_splits가 원래 단위로 되돌려 기록한다."""
    return DecisionTreeClassifier(max_depth=int(p.get("max_depth", 2)), min_samples_leaf=int(p.get("min_samples_leaf", 5)),
                                  class_weight=_class_weight(p.get("class_weight", "balanced")),
                                  random_state=int(p.get("random_state", 0)))


# 클래스 균형 규칙: class_weight를 받는 모델(로지스틱, SVM)은 class_weight="balanced"로,
# 숲 모델(랜덤 포레스트, 엑스트라 트리)은 class_weight="balanced_subsample"로,
# 결정 트리는 class_weight="balanced"로, class_weight가 없는 모델(LDA, QDA, 나이브 베이즈)은 priors=[0.5, 0.5]로 실패·성공을 같은 비중으로 본다.
BUILDERS = {"logistic_regression": _logistic_regression, "rbf_svm": _rbf_svm, "shrinkage_lda": _shrinkage_lda,
            "reg_qda": _reg_qda, "gaussian_nb": _gaussian_nb, "random_forest": _random_forest, "extra_trees": _extra_trees,
            "decision_tree": _decision_tree}


def build_model(spec, seed=0):
    if spec["name"] not in BUILDERS:
        raise ValueError(f"알 수 없는 모델: {spec['name']}. 사용 가능: {list(BUILDERS)}")
    pipe = Pipeline([("scaler", StandardScaler()), ("model", BUILDERS[spec["name"]](spec.get("parameters", {})))])
    grid = spec.get("grid")
    if not grid:
        return pipe
    param_grid = {f"model__{k}": v for k, v in grid.items()}
    inner = StratifiedKFold(n_splits=int(spec.get("inner_cv", 4)), shuffle=True, random_state=seed)
    return GridSearchCV(pipe, param_grid, cv=inner, scoring="roc_auc", refit=True)


def score(model, X):
    """AUC용 연속 점수: decision_function(양수=성공 쪽), 없으면 predict_proba[:,1].
    임계값은 model.predict(로지스틱 0.5 = decision 0, SVM decision 0, LDA·QDA 사후확률 0.5 = decision 0,
    나이브 베이즈·숲 모델은 decision_function이 없어 P(성공) 0.5)."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def chosen_params(model):
    if isinstance(model, GridSearchCV):
        return {k.replace("model__", ""): v for k, v in model.best_params_.items()}
    return {}
