"""Validate GPT/Claude submissions and compare paired episode-level predictions."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SPLITS = Path(__file__).resolve().parents[1] / "splits" / "mixed91_v1"
RESULTS = SPLITS.parents[1] / "results"
ID = ["source", "file_name"]
KEY = ["repeat", "fold", *ID]
SUBMISSION = ["run_id", "method", "split_version", *KEY, "y_true", "p_success",
              "y_pred", "route_pred", "fallback_used"]
METRICS = ["domain_macro_ba", "real_ba", "sim_ba", "accuracy", "fail_recall",
           "real_fail_recall", "sim_fail_recall", "domain_auc", "domain_auc_fail", "domain_auc_success"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def dump_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def reference(stage, directory=SPLITS):
    meta = read_json(directory / "metadata.json")
    for name in ("episodes.csv", "outer_folds.csv", "inner_folds.csv"):
        if digest(directory / name) != meta["sha256"][name]:
            raise ValueError(f"Split digest mismatch: {name}")
    fields = {k: meta[k] for k in ("split_version", "label_version", "sha256")}
    signature = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if signature != meta["split_sha256"]:
        raise ValueError("Split bundle digest mismatch")
    episodes = pd.read_csv(directory / "episodes.csv")
    if episodes.duplicated(ID).any():
        raise ValueError("Duplicate episode key in episodes.csv")
    dev = episodes[episodes.split_role == "dev"]
    if stage == "oof":
        outer = pd.read_csv(directory / "outer_folds.csv")
        expected = outer.merge(dev[ID + ["label"]], on=ID, validate="many_to_one")
        if len(expected) != len(outer) or expected.duplicated(["repeat", *ID]).any():
            raise ValueError("Invalid outer fold membership")
    else:
        expected = episodes[episodes.split_role == "holdout"].assign(repeat=-1, fold=-1)
    expected = expected[KEY + ["label"]].rename(columns={"label": "y_true"})
    return expected, dev, meta["split_version"], signature


MODEL = dict(family="logistic_regression", penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=2000)


def read_submission(path, meta, method, stage, expected, version, split_hash):
    if not isinstance(meta, dict):
        raise ValueError(f"{method}: run_meta.json must be an object")
    for field in ("run_id", "code_commit", "feature_ids", "feature_spec_id", "imputation", "fits"):
        if not meta.get(field):
            raise ValueError(f"{method}: missing run_meta.json field {field}")
    if not isinstance(meta["feature_ids"], list) or not all(isinstance(k, str) and k for k in meta["feature_ids"]):
        raise ValueError(f"{method}: feature_ids must list the ordered input features")
    for field, value in dict(method=method, split_version=version, split_sha256=split_hash,
                             model=MODEL, c_grid=[0.1, 1, 10], inner_metric="domain_macro_ba",
                             scaler="StandardScaler", decision_threshold=0.5,
                             scaler_scope="common" if method == "gpt" else "per_domain").items():
        if meta.get(field) != value:
            raise ValueError(f"{method}: wrong metadata {field}, expected {value}")
    if method == "claude" and not meta.get("router_version"):
        raise ValueError("claude: missing router_version")
    for repeat, fold in expected[["repeat", "fold"]].drop_duplicates().itertuples(index=False):
        fit_id = f"r{repeat:02d}_f{fold:02d}" if stage == "oof" else "final"
        fit = meta["fits"].get(fit_id) if isinstance(meta["fits"], dict) else None
        needed = ["C"] if method == "gpt" else ["real_C", "sim_C"]
        if (not isinstance(fit, dict) or fit.get("threshold") != 0.5
                or any(type(fit.get(k)) not in (int, float) or fit[k] not in meta["c_grid"] for k in needed)):
            raise ValueError(f"{method}: missing or invalid fitted C/threshold in fits.{fit_id}")
    pred = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SUBMISSION) - set(pred)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    for col, val in [("method", method), ("run_id", meta["run_id"]), ("split_version", version)]:
        if not pred[col].eq(val).all():
            raise ValueError(f"{method}: CSV and metadata disagree on {col}")
    if stage == "holdout":
        if not pred[["repeat", "fold"]].eq("").all().all():
            raise ValueError(f"{method}: holdout repeat and fold must be empty")
        pred[["repeat", "fold"]] = -1
    numeric = ["repeat", "fold", "y_true", "y_pred"] if stage == "oof" else ["y_true", "y_pred"]
    for col in numeric:
        if not pred[col].str.fullmatch("[0-9]+").all():
            raise ValueError(f"{method}: invalid integer {col}")
        pred[col] = pred[col].astype(int)
    # Preserve which side of 0.5 a full-precision exported float was on.
    pred["p_success"] = pred.p_success.map(float)
    if not pred.p_success.between(0, 1).all() or not pred.y_pred.eq((pred.p_success >= 0.5).astype(int)).all():
        raise ValueError(f"{method}: invalid probability or prediction inconsistent with threshold")
    if method == "claude":
        valid_route = pred.route_pred.isin(["real", "sim"]) | (pred.route_pred.eq("unknown") & pred.fallback_used.eq("true"))
        valid_route &= pred.fallback_used.isin(["true", "false"])
    else:
        valid_route = pred.route_pred.eq("") & pred.fallback_used.eq("")
    if not valid_route.all():
        raise ValueError(f"{method}: invalid route_pred or fallback_used")
    if pred.duplicated(KEY).any():
        raise ValueError(f"{method}: duplicate prediction keys")
    joined = expected.merge(pred, on=KEY, how="outer", indicator=True, suffixes=("", "_submitted"),
                            validate="one_to_one")
    wrong = joined["_merge"].ne("both") | joined.y_true.ne(joined.y_true_submitted)
    if wrong.any():
        raise ValueError(f"{method}: missing/extra key, wrong fold or label: {joined.loc[wrong, KEY].head(3).to_dict('records')}")
    keep = ["p_success", "y_pred", "route_pred", "fallback_used"]
    return joined[KEY + keep].rename(columns={c: f"{method}_{c}" for c in keep})


def episode_numbers(names):
    return np.array([int(Path(n).stem.rsplit("_", 1)[1]) for n in names]).reshape(-1, 1)


def baselines(expected, dev):
    """Diagnostics use only the training labels; episode number/source are evaluation metadata."""
    result = []
    dev = dev.set_index(ID)
    for (repeat, fold), valid in expected.groupby(["repeat", "fold"]):
        train = dev if repeat == -1 else dev.drop(pd.MultiIndex.from_frame(valid[ID]))
        for source, target in valid.groupby("source"):
            domain_train = train.xs(source)
            number_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            number_model.fit(episode_numbers(domain_train.index), domain_train.label)
            scores = {"majority": train.label.mean(), "oracle_source_majority": domain_train.label.mean(),
                      "oracle_source_episode_number": number_model.predict_proba(episode_numbers(target.file_name))[:, 1]}
            for name, score in scores.items():
                rows = target.assign(method=name, p_success=score)
                result.append(rows.assign(y_pred=(rows.p_success >= .5).astype(int)))
    return pd.concat(result, ignore_index=True)


def evaluate(data):
    correct = data.y_pred.eq(data.y_true)
    fail = data.y_true.eq(0)
    result = dict(n=len(data), accuracy=correct.mean(), fail_n=int(fail.sum()),
                  fail_detected=int(correct[fail].sum()), fail_recall=correct[fail].mean())
    result["fail_missed"] = result["fail_n"] - result["fail_detected"]
    for actual in (0, 1):
        for predicted in (0, 1):
            result[f"cm_{actual}{predicted}"] = int((data.y_true.eq(actual) & data.y_pred.eq(predicted)).sum())
    for source in ("real", "sim"):
        group = data.source.eq(source)
        detected = correct[group & fail]
        result.update({f"{source}_ba": (detected.mean() + correct[group & ~fail].mean()) / 2,
                       f"{source}_fail_n": len(detected), f"{source}_fail_detected": int(detected.sum()),
                       f"{source}_fail_recall": detected.mean()})
    result["domain_macro_ba"] = (result["real_ba"] + result["sim_ba"]) / 2
    for suffix, subset in [("", data), ("_fail", data[fail]), ("_success", data[~fail])]:
        result["domain_auc" + suffix] = roc_auc_score(subset.source.eq("sim"), subset.p_success)
    return result


def corrected_test(paired):
    """Two-sided Nadeau–Bengio approximation on paired outer-fold macro-BA differences."""
    differences, ratios = [], []
    for _, repeat in paired.groupby("repeat"):
        for _, fold in repeat.groupby("fold"):
            correct = fold[["source", "y_true"]].copy()
            for method in ("gpt", "claude"):
                correct[method] = fold[f"{method}_y_pred"].eq(fold.y_true)
            strata = correct.groupby(["source", "y_true"])[["gpt", "claude"]].mean()
            if len(strata) != 4:
                raise ValueError("Each outer validation fold must contain all four strata")
            differences.append((strata.claude - strata.gpt).mean() * 100)
            ratios.append(len(fold) / (len(repeat) - len(fold)))
    n = len(differences)
    mean = np.mean(differences)
    ratio = np.mean(ratios)
    se = np.sqrt((1 / n + ratio) * np.var(differences, ddof=1))
    stats = dict(n=n, df=n-1, mean_pp=mean, test_train_ratio=ratio, se_pp=se,
                 t=None, p=None, ci_low_pp=None, ci_high_pp=None)
    if se > 1e-12:
        t_value = mean / se
        margin = student_t.ppf(0.975, n-1) * se
        stats.update(t=t_value, p=2 * student_t.sf(abs(t_value), n-1),
                     ci_low_pp=mean-margin, ci_high_pp=mean+margin)
    return stats


def stage_scores(paired, dev, stage, version):
    """Keep complete failure cases and original keys even when Claude misroutes an episode."""
    paired = paired.sort_values(KEY).copy()
    methods = []
    for method in ("gpt", "claude"):
        paired[f"{method}_correct"] = paired[f"{method}_y_pred"].eq(paired.y_true)
        methods.append(paired[KEY + ["y_true"]].assign(method=method, p_success=paired[f"{method}_p_success"],
                                                      y_pred=paired[f"{method}_y_pred"]))
    g, c = paired.gpt_correct, paired.claude_correct
    paired["correct_pair"] = np.select([g & c, g, c], ["both", "gpt_only", "claude_only"], default="neither")
    base = baselines(paired[KEY + ["y_true"]], dev)
    methods.append(base)
    scores = pd.DataFrame([dict(stage=stage, method=method, repeat=r, **evaluate(group))
                           for (method, r), group in pd.concat(methods).groupby(["method", "repeat"])])
    base = base.assign(run_id="baseline_" + base.method, split_version=version, route_pred="", fallback_used="")
    if stage == "holdout":
        for frame in (paired, base):
            frame["repeat"] = ""
            frame["fold"] = ""
    return paired, scores, base[SUBMISSION]


def number(value):
    return "산출 불가" if value is None else f"{value:.6g}"


def routing_table(frame):
    counts = pd.crosstab(frame.source, frame.claude_route_pred).reindex(
        index=["real", "sim"], columns=["real", "sim", "unknown"], fill_value=0)
    return ["| 실제 출처 | Real로 추정 | Sim으로 추정 | 판별 유보 | 대체 경로 사용 |",
            "|---|---:|---:|---:|---:|"] + [
        f"| {src} | {row.real} | {row.sim} | {row.unknown} | "
        f"{int((frame.source.eq(src) & frame.claude_fallback_used.eq('true')).sum())} |"
        for src, row in counts.iterrows()]


def write_results(out, datasets, dev, meta, version, signature, inputs):
    stages, all_scores, base = {}, [], []
    for stage, data in datasets.items():
        paired, scores, diagnostic = stage_scores(data, dev, stage, version)
        stages[stage] = paired
        paired.to_csv(out / ("paired_episodes.csv" if stage == "oof" else "holdout_table.csv"), index=False)
        base.append(diagnostic)
        all_scores.append(scores)
    pd.concat(base).to_csv(out / "baseline_predictions.csv", index=False)
    scores = pd.concat(all_scores, ignore_index=True)
    dev_scores = scores[scores.stage == "oof"].copy()
    summary = []
    for (stage, method), group in scores.groupby(["stage", "method"]):
        for metric in METRICS + ["n", "fail_n", "fail_detected", "fail_missed", "cm_00", "cm_01", "cm_10", "cm_11"]:
            values = group[metric]
            summary.append(dict(stage=stage, method=method, metric=metric,
                unit="fraction" if metric in METRICS else "count", mean=values.mean(),
                sd=values.std() if len(values)>1 else None, min=values.min(), max=values.max()))
    by_method = dev_scores.set_index(["method", "repeat"])
    delta = 100 * (by_method.loc["claude", METRICS] - by_method.loc["gpt", METRICS])
    dev_scores["claude_minus_gpt_primary_pp"] = dev_scores.repeat.map(delta["domain_macro_ba"])
    dev_scores.to_csv(out / "per_repeat.csv", index=False)
    for metric, values in delta.items():
        summary.append(dict(stage="oof", method="claude_minus_gpt", metric=metric, unit="pp",
            mean=values.mean(), sd=values.std(), min=values.min(), max=values.max(),
            claude_wins=int((values > 1e-10).sum()), gpt_wins=int((values < -1e-10).sum()),
            ties=int((values.abs() <= 1e-10).sum())))
    nb = corrected_test(stages["oof"])
    for key, val in nb.items():
        summary.append(dict(stage="oof", method="claude_minus_gpt", metric="nb_"+key,
                            unit="pp" if key.endswith("_pp") else "statistic", mean=val))
    gap = delta["domain_macro_ba"]
    title = "Real·Sim 통합 분류 비교"
    if any(m.get("purpose") == "synthetic_validation" for m in meta.values()):
        title = "집계기 검증용 가상 예측 · " + title
    lines = ["# " + title, "",
             f"분할 버전은 `{version}`이며 분할 묶음의 SHA-256은 `{signature}`이다.",
             f"GPT 실행은 `{meta['gpt']['run_id']}`, Claude 실행은 `{meta['claude']['run_id']}`이다.",
             "", "## 개발 74개 · 반복별 검증", "",
             "| 방법 | Real 균형 정확도 | Sim 균형 정확도 | 두 환경 평균 | 전체 정확도 | 실패 재현율 |",
             "|---|---:|---:|---:|---:|---:|"]
    for method, group in dev_scores.groupby("method"):
        avg = group.mean(numeric_only=True)
        lines.append(f"| {method} | {avg.real_ba:.1%} | {avg.sim_ba:.1%} | {avg.domain_macro_ba:.1%} | "
                     f"{avg.accuracy:.1%} | {avg.fail_recall:.1%} |")
    lines.extend(["", f"20개 반복의 주 지표 차이(Claude−GPT)는 평균 {gap.mean():+.2f}%p, "
                  f"표준편차 {gap.std():.2f}%p, 범위 {gap.min():+.2f}~{gap.max():+.2f}%p였다. "
                  f"Claude 우세 {(gap>1e-10).sum()}회, GPT 우세 {(gap < -1e-10).sum()}회, "
                  f"동률 {(gap.abs()<=1e-10).sum()}회였다.", "",
                  f"보정된 반복 CV t검정은 100개 외부 fold의 짝지은 차이를 사용했다. 평균 차이 "
                  f"{nb['mean_pp']:+.2f}%p, 보정 표준오차 {nb['se_pp']:.3f}%p, 자유도 {nb['df']}, "
                  f"t = {number(nb['t'])}, 양측 p = {number(nb['p'])}, 근사 95% 구간 "
                  f"[{number(nb['ci_low_pp'])}, {number(nb['ci_high_pp'])}]%p. "
                  "fold 차이의 분산이 0이면 검정 통계량과 구간을 비운다.",
                  "", "## 개발 라우팅", "", "같은 74개 에피소드를 반복당 한 번씩 판정한 합계다.", "",
                  *routing_table(stages["oof"]), "",
                  "per_repeat.csv에 반복별 실패 탐지 건수와 분모, 혼동행렬, 실제 라벨별 도메인 AUC가 있다. "
                  "AUC는 Sim을 양성으로 두고 성공 확률을 점수로 쓴다."])
    if "holdout" in stages:
        held = stages["holdout"]
        only_g = held[held.correct_pair == "gpt_only"]
        only_c = held[held.correct_pair == "claude_only"]
        b, c = len(only_g), len(only_c)
        p = binomtest(b, b+c, 0.5).pvalue if b+c else 1.0
        for key, val in [("gpt_only", b), ("claude_only", c), ("exact_mcnemar_p", p)]:
            summary.append(dict(stage="holdout", method="paired", metric=key, unit="p" if key.endswith("_p") else "count", mean=val))
        lines.extend(["", "## 기존 고정 보류 17개 재평가", "",
                      "| 방법 | Real 균형 정확도 | Sim 균형 정확도 | 두 환경 평균 | 실패 탐지 / 실제 실패 |",
                      "|---|---:|---:|---:|---:|"])
        for row in scores[scores.stage == "holdout"].itertuples():
            lines.append(f"| {row.method} | {row.real_ba:.1%} | {row.sim_ba:.1%} | {row.domain_macro_ba:.1%} | "
                         f"{row.fail_detected}/{row.fail_n} |")
        lines.extend(["", f"GPT만 정답 {b}건, Claude만 정답 {c}건. 정오 차이의 양측 exact McNemar p = {number(p)}.", ""])
        for name, subset in [("GPT", only_g), ("Claude", only_c)]:
            ids = ", ".join(f"{r.source}/{r.file_name}" for r in subset.itertuples())
            lines.append(f"- {name}만 정답인 사례는 {ids or '없음'}.")
        lines.extend(["", *routing_table(held)])
    else:
        lines.extend(["", "보류 예측은 제출 전이다."])
    lines.extend(["", "## 실행 근거", "",
                  f"집계기 SHA-256은 `{digest(Path(__file__))}`이다.", ""])
    for name, path in inputs.items():
        lines.append(f"- {name} · `{path.name}` · SHA-256 `{digest(path)}`")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    (out / "report.md").write_bytes(("\n".join(lines)+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-id", required=True, help="new directory under shared/results")
    for method in ("gpt", "claude"):
        parser.add_argument(f"--{method}-dev", required=True, type=Path)
        parser.add_argument(f"--{method}-holdout", type=Path)
        parser.add_argument(f"--{method}-meta", type=Path, help="default: run_meta.json beside development predictions")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.comparison_id) or args.comparison_id.endswith("."):
        parser.error("comparison-id must be a single directory name")
    if bool(args.gpt_holdout) != bool(args.claude_holdout):
        parser.error("불완전 실행: both holdout CSVs are required for holdout evaluation")
    out = RESULTS / args.comparison_id
    if out.exists():
        parser.error(f"Output already exists: {out}")
    datasets, inputs, meta = {}, {}, {}
    for method in ("gpt", "claude"):
        path = getattr(args, method + "_meta") or getattr(args, method + "_dev").with_name("run_meta.json")
        inputs[method+"_meta"] = path
        meta[method] = read_json(path)
    for stage in (["oof", "holdout"] if args.gpt_holdout else ["oof"]):
        expected, dev, version, signature = reference(stage)
        paired = expected.copy()
        for method in ("gpt", "claude"):
            path = getattr(args, method + ("_dev" if stage == "oof" else "_holdout"))
            rows = read_submission(path, meta[method], method, stage, expected, version, signature)
            paired = paired.merge(rows, on=KEY, validate="one_to_one")
            inputs[method+"_"+stage] = path
        datasets[stage] = paired
    for key in ("feature_ids", "feature_spec_id", "imputation"):
        if meta["gpt"][key] != meta["claude"][key]:
            raise ValueError(f"Comparison protocol mismatch: {key}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        write_results(stage, datasets, dev, meta, version, signature, inputs)
        stage.rename(out)
    print(f"COMPLETE: {out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as error:
        sys.exit(f"INCOMPLETE (불완전 실행): {error}")
