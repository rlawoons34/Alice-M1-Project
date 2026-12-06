"""Compare fixed and training-selected Real/Sim features on the shared episode folds."""
import ast
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("real", "sim")
KEY = ["source", "file_name"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(table, path):
    table.to_csv(path, index=False, encoding="utf-8-sig")


def prepare(config):
    repo = (ROOT / config["repository"]).resolve()
    split = repo / config["split_folder"]
    eda = repo / config["eda_folder"]
    meta = json.loads((split / "metadata.json").read_text(encoding="utf-8-sig"))
    assert meta["split_sha256"] == config["split_sha256"]
    for name, expected in meta["sha256"].items():
        assert digest(split / name) == expected, name
    episodes = pd.read_csv(split / "episodes.csv")
    dev = episodes.loc[episodes.split_role == "dev", KEY + ["label"]].sort_values(KEY)
    assert len(dev) == 74 and len(episodes) - len(dev) == 17
    base = eda / "out/episode_features.csv"
    strict = eda / "out_strict5/A_episode_values.csv"
    tables = [(base, config["common27"]), (strict, config["strict5"])]
    for path, features in tables:
        values = pd.read_csv(path).rename(columns={"domain":"source","file":"file_name"})
        if path == base:
            values["label"] = values.label.map({"success":1,"fail":0})
        dev = dev.merge(values[KEY + ["label"] + features], on=KEY + ["label"],
                        validate="one_to_one", how="left", indicator=True)
        assert dev["_merge"].eq("both").all()
        dev = dev.drop(columns="_merge")
    direction = pd.read_csv(eda / "out/cohens_d_table.csv")
    assert direction.loc[direction.same_sign, "feature"].tolist() == config["fixed13"]
    audit = {str(p.relative_to(repo)): digest(p) for p in
             [base, strict, eda / "out/cohens_d_table.csv", eda / "cohens_d_real_vs_sim.py",
              eda / "strict5_direction_real_vs_sim.py", repo / "src/features/strict5.py",
              split / "metadata.json"]}
    return dev.reset_index(drop=True), split, repo, audit


def feature_definitions(repo, cfg):
    definitions = {}
    for name in cfg["common27"]:
        if name.startswith("pre_posture_"):
            desc = "놓기 직전 1초 작업 팔 관절 state 평균 (rad)"
        elif name.startswith("delta_posture_"):
            desc = "놓기 직전 1초 작업 팔 관절 state 평균 − 잡기 직후 0.5초 평균 (rad)"
        elif name.startswith("pre_wrist_range_"):
            desc = "놓기 직전 1초 작업 손목 관절 state 최댓값 − 최솟값 (rad)"
        else:
            desc = {
                "pre_speed_ratio":"놓기 직전 1초 관절 속력 평균 / 운반 중 관절 속력 중앙값 (무차원)",
                "transport_speed_med":"운반 중 7관절 속도 벡터 노름 중앙값 (rad/s)",
                "transport_jerk_rms":"운반 중 7관절 저크 노름 RMS (rad/s³)",
                "carry_duration_s":"놓기 시각 − 잡기 시각 (s)",
                "transport_grip_sd":"운반 중 정규화한 작업 손 4손가락 평균 닫힘의 표준편차 (무차원)",
                "track_err_transport":"운반 중 7관절 action − state 오차 노름 평균 (rad)",
                "track_err_pre":"놓기 직전 1초 7관절 action − state 오차 노름 평균 (rad)",
                "post_speed_ratio":"놓기 직후 1초 7관절 속력 평균 / 운반 중 속력 중앙값 (무차원)",
                "post_disp":"놓기 직후 1초 창의 처음과 끝 7관절 state 차이의 노름 (rad)",
                "post_reclose_max":"놓기 직후 1초 정규화 닫힘 최댓값 (무차원)"}[name]
        definitions[name] = desc
    source = ast.parse((repo / "src/features/strict5.py").read_text(encoding="utf-8-sig"))
    spec = next(node.value for node in source.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "FEATURES" for t in node.targets))
    for key, value in zip(spec.keys, spec.values):
        definitions[key.value] = f"{value.elts[3].value} ({value.elts[2].value})"
    return definitions


def signed_columns(x, rows, columns, y, domain):
    differences = []
    for d in DOMAINS:
        vals = [x[np.ix_(rows[(domain[rows] == d) & (y[rows] == v)], columns)] for v in [0, 1]]
        variances = sum((np.isfinite(a).sum(axis=0) - 1) * np.nanvar(a, axis=0, ddof=1) for a in vals)
        diff = np.nanmean(vals[1], axis=0) - np.nanmean(vals[0], axis=0)
        differences.append(np.where(variances > 0, diff, np.nan))
    return columns[(differences[0] * differences[1]) > 0]


def fit(model_key, param, x, y, cfg):
    if model_key == "tree":
        estimator = DecisionTreeClassifier(**cfg["model_parameters"]["tree"])
    else:
        settings = dict(cfg["model_parameters"]["logreg-l2"], C=param)
        estimator = LogisticRegression(**settings)
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), estimator)
    return model.fit(x, y)


def balanced_weights(y, domain):
    weights = np.zeros(len(y))
    for d in DOMAINS:
        for label in (0, 1):
            mask = (domain == d) & (y == label)
            assert mask.any()
            weights[mask] = 0.5 / mask.sum()
    return weights


def drops(model, x, y, domain, weights):
    """Exact expected score loss; uniform donor marginal includes the unchanged value."""
    result = np.zeros((2, x.shape[1]))
    for d_i, d in enumerate(DOMAINS):
        mask = domain == d
        val = x[mask]
        labels = y[mask]
        n, width = val.shape
        base = (model.predict_proba(val)[:, 1] >= 0.5) == labels
        # For each feature, all n recipients receive each of the n donor values.
        mixed = np.broadcast_to(val[None, :, None, :], (width, n, n, width)).copy()
        for col in range(width):
            mixed[col, :, :, col] = val[None, :, col]
        scores = model.predict_proba(mixed.reshape(-1, width))[:, 1].reshape(width, n, n)
        correct = ((scores >= 0.5) == labels[None, :, None]).mean(axis=2)
        result[d_i] = 100 * ((base - correct) @ weights[mask])
    return result


def probability(model, x):
    return np.full(len(x), 0.5) if model is None else model.predict_proba(x)[:, 1]


def run(config_path):
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    data, split, repo, inputs = prepare(cfg)
    columns = cfg["common27"] + cfg["strict5"]
    x = data[columns].to_numpy(float)
    y = data.label.to_numpy()
    domain = data.source.to_numpy()
    keys = pd.MultiIndex.from_frame(data[KEY])
    def split_rows(table):
        ids = keys.get_indexer(pd.MultiIndex.from_frame(table[KEY]))
        assert min(ids) >= 0 and len(ids) == len(set(ids))
        return ids
    def indices(names):
        return np.array([columns.index(name) for name in names], dtype=int)
    fixed = {g:indices(cfg[g]) for g in ("strict5","common27","fixed13")}
    fixed.update({g:indices(names) for g, names in cfg["fixed_pairs"].items()})
    outer = pd.read_csv(split / "outer_folds.csv")
    inner = pd.read_csv(split / "inner_folds.csv")
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / cfg["output_root"] / stamp
    out.mkdir(parents=True)
    print(out, flush=True)
    manifest = out / (cfg["experiment_name"] + "__run.json")
    save_json(manifest, {"status":"running","experiment":cfg})
    predictions, selection, pfi, inner_audit = [], [], [], []
    dev_weights = balanced_weights(y, domain)
    for (repeat, fold), table in outer.groupby(["repeat","fold"]):
        test = split_rows(table)
        train = np.setdiff1d(np.arange(len(data)), test)
        parts = inner[(inner.repeat == repeat) & (inner.outer_fold == fold)]
        assert set(split_rows(parts)) == set(train)
        inner_weights = np.zeros(len(y))
        inner_weights[train] = balanced_weights(y[train], domain[train])
        val_parts = [split_rows(v) for _, v in parts.groupby("inner_fold")]
        for key in cfg["model_parameters"]:
            params = cfg["model_parameters"][key].get("C", [None])
            def train_model(rows, cols, param):
                return fit(key, param, x[np.ix_(rows,cols)], y[rows], cfg) if len(cols) else None
            def publish(group, cols, param, model):
                probs = probability(model, x[np.ix_(test,cols)])
                predictions.append(pd.DataFrame(dict(group=group, model=key, repeat=repeat,
                    fold=fold, source=domain[test], file_name=data.file_name.to_numpy()[test],
                    y_true=y[test], p_success=probs, y_pred=(probs >= 0.5).astype(int))))
                selection.append(dict(group=group,model=key,repeat=repeat,fold=fold,
                    C=param,features="|".join(columns[c] for c in cols),n_features=len(cols)))
            for group in [*fixed, "train_direction"]:
                def get_cols(rows):
                    return signed_columns(x, rows, fixed["common27"], y, domain) if group == "train_direction" else fixed[group]
                is_parent = group in ("fixed13","common27")
                scores = np.zeros(len(params))
                fitted = []
                for j, valid in enumerate(val_parts):
                    tr = np.setdiff1d(train, valid)
                    cols_i = get_cols(tr)
                    valid_x = x[np.ix_(valid, cols_i)]
                    models = []
                    for k, param in enumerate(params):
                        m = train_model(tr, cols_i, param)
                        preds = probability(m, valid_x) >= 0.5
                        scores[k] += ((preds == y[valid]) * inner_weights[valid]).sum() / 2
                        models.append(m)
                    fitted.append((valid, valid_x, models))
                    if group == "train_direction" and key == "logreg-l2":
                        inner_audit.append(dict(repeat=repeat,fold=fold,inner_fold=j,
                            features="|".join(columns[c] for c in cols_i)))
                best = int(np.argmax(scores.round(12)))
                param = params[best]
                cols = get_cols(train)
                model = train_model(train, cols, param)
                publish(group, cols, param, model)
                if not is_parent:
                    continue
                importance = sum(drops(models[best], v_x, y[v], domain[v], inner_weights[v])
                                 for v, v_x, models in fitted)
                ranks = np.argsort(-importance.mean(axis=0).round(10), kind="stable")
                for size in ([2,3] if group == "fixed13" else [3]):
                    chosen = cols[ranks[:size]]
                    publish(f"{group}_top{size}", chosen, param, train_model(train, chosen, param))
                if group == "fixed13":
                    external = drops(model, x[np.ix_(test,cols)], y[test], domain[test], dev_weights[test])
                    for j,c in enumerate(cols):
                        pfi.append(dict(model=key,repeat=repeat,fold=fold,feature=columns[c],
                            real_pp=external[0,j],sim_pp=external[1,j],inner_real_pp=importance[0,j],
                            inner_sim_pp=importance[1,j]))
        if fold == 4 and repeat % 5 == 4:
            print(f"Finished {repeat+1}/20 repeats", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert set(pred.group.unique()) == set(cfg["groups"])
    assert pred.groupby(["group","model","source","file_name"]).size().eq(20).all()
    assert not pred.duplicated(["group","model","repeat","source","file_name"]).any()
    write_csv(pred, out/"oof_predictions.csv")
    write_csv(pd.DataFrame(selection), out/"fold_selections.csv")
    write_csv(pd.DataFrame(inner_audit), out/"inner_direction.csv")
    write_csv(pd.DataFrame(pfi), out/"fold_pfi.csv")
    write_csv(data, out/"development_features.csv")
    meta = dict(status="trained",run_id=stamp,experiment=cfg,split="Real 40 + Sim 34, holdout 0",
                feature_definitions=feature_definitions(repo,cfg),input_sha256=inputs,
                windows="공통 27개는 선행 EDA의 계산값. 잡기 직후 0.5초, 운반은 잡기+0.5초부터 놓기−1초, 놓기 전후 각 1초. 관절 ID는 sh=어깨/el=팔꿈치/wr=손목, p=pitch/r=roll/y=yaw. 오른팔 sh_r,sh_y,wr_y,wr_r은 거울 변환.",
                source_sha256={Path(__file__).name:digest(Path(__file__)),config_path.name:digest(config_path)},
                versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,
                              pandas=pd.__version__,matplotlib=matplotlib.__version__),
                command=f".\\.venv-strict5\\Scripts\\python.exe -I -B src/comparison/mixed_direction_pfi.py experiments/{config_path.name}",
                output_files=["oof_predictions.csv","fold_selections.csv","inner_direction.csv",
                              "fold_pfi.csv","development_features.csv"])
    save_json(manifest,meta)
    from mixed_direction_report import report
    report(out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]).resolve())
