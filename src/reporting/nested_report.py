"""반복 중첩 교차검증 실험의 PDF 보고서. 공통 부품(글꼴, 표, 그림, 해석 파싱)은 pdf_report.py를 쓴다."""
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, SimpleDocTemplate, Spacer

from experiment.paths import PROJECT_ROOT
from reporting import pdf_report as R
from reporting.pdf_report import P, f3, image, lines_to_flow, md_inline, nice_name, table

TYPE_KO = {"high_release": "높게 놓음", "box_moved": "상자 움직임", "low_release_landing": "낮게 놓았는데 착지 실패",
           "unclear": "불분명", "unlabeled_failure": "라벨 없는 실패", "success": "성공(성공이라고 맞힌 비율)"}

GUIDE = dict(R.FIGURE_GUIDE)
GUIDE["01_"] = ("두 특징 산점도와 모델의 경계",
                "점 하나가 에피소드 하나({n}개 전체)다. 파란 원 = 성공, 주황 X = 실패. 점선은 {n}개 전체로 학습한 최종 모델의 경계, 배경색은 "
                "그 영역을 어느 쪽으로 판단하는지(파랑 = 성공 쪽)다. 검은 동그라미는 바깥 Test로 들어갔을 때 반복 {nr}번 중 절반 이상 틀린 에피소드다. "
                "라벨 S/F = 실제 성공/실패, 숫자 = 에피소드 번호.")
GUIDE["04_"] = ("ROC 곡선 (반복 1회차 바깥 Test {n}개)", "왼쪽 위로 붙을수록 좋다. 대각선은 무작위 수준이다.")
GUIDE["05_"] = ("반복별 AUC 분포",
                "바깥 분할을 {nr}번 바꿔, 반복마다 {n}개 Test 예측을 모아 AUC 1개씩을 얻었다. 세로 막대 = 중앙값, 가로선 = 5~95% 범위. "
                "회색 = 기준선, 초록 = 특징 하나만, 파랑 = 본 모델.")
GUIDE["06_"] = ("Test 구성에 따른 흔들림",
                "Test {ts}개짜리 묶음 {ne}개({k}묶음 × {nr}번) 각각의 정확도(왼쪽)와 AUC(오른쪽)를 점으로 찍었다. 같은 모델이라도 어떤 에피소드가 "
                "Test에 들어가느냐에 따라 정확도가 크게 달라진다. 가로선 = 최저~최고, 세로 막대 = 중앙값. 고정 Test 한 번의 점수를 믿기 어려운 이유다.")
GUIDE["07_"] = ("실패 유형별로 무엇을 잡는가",
                "영상 관찰로 붙인 실패 유형별로, 바깥 Test 예측 중 맞힌 비율이다(실패 유형 = 실패라고 맞힌 비율, 성공 = 성공이라고 맞힌 비율). "
                "막대 하나가 모델 하나다. 유형 라벨은 결과를 나눠 보는 데만 썼고 모델 입력에는 넣지 않았다.")

GUIDE["08_"] = ("특징 짝별 산점도 (오분류 강조)",
                "특징이 3개 이상인 모델에서 특징 두 개씩 짝지은 모든 조합을 원래 값 그대로 찍었다(투영·결정경계 없음). "
                "파란 원 = 성공, 빨간 X = 실패, 숫자 = 에피소드 번호. 검은 원은 바깥 Test로 들어갔을 때 반복 {nr}번 중 절반 이상 틀린 에피소드이고, "
                "옆의 'F→S'는 실제 실패를 다수결로 성공이라 예측했다는 뜻이다. 검은 원이 어느 짝에서도 성공·실패 무리 안쪽에 섞여 있으면 "
                "이 특징들로는 가르기 어려운 에피소드다. 같은 그림의 라벨판·전체 페이지는 figures/08_pairwise_*__<모델>.pdf, "
                "점 데이터는 <모델>/scatter/scatter_points.csv.")
GUIDE["09_"] = ("계수 안정성",
                "칸 하나가 선형 모델 하나다. 특징마다 바깥 평가 {ne}번에서 다시 학습한 표준화 계수를 점으로 찍었다(파랑 = 중앙값 양수 = 값이 클수록 성공 쪽, "
                "주황 = 중앙값 음수 = 값이 클수록 실패 쪽). 검은 막대 = 중앙값, 오른쪽 숫자 = {ne}번 중 같은 부호가 나온 횟수. "
                "점들이 0선 양쪽에 걸쳐 있으면 그 특징의 방향은 학습 데이터 구성에 따라 뒤집힌다.")
GUIDE["10_"] = ("순열 중요도",
                "칸 하나가 모델 하나다. 바깥 평가마다 학습이 끝난 모델은 그대로 두고, 바깥 Test({ts}개)에서 특징 하나의 값만 에피소드끼리 "
                "10번 무작위로 섞어 AUC가 얼마나 떨어지는지 평균을 냈다. 점 하나 = 바깥 Test 하나({ne}개), 검은 막대 = 평균, 가로선 = 5~95% 범위, "
                "오른쪽 숫자 = {ne}번 중 AUC가 떨어진 횟수. 오른쪽(양수)으로 멀수록 모델이 그 특징에 기대고 있다는 뜻이고, 0 근처면 그 특징을 섞어도 "
                "예측이 거의 안 변한다. Test가 {ts}개라 AUC 한 칸이 크고(실패·성공이 3~5개씩이면 약 0.04~0.11) 점이 띄엄띄엄 찍힌다. 서로 비슷한 정보를 가진 특징은 하나만 "
                "섞으면 다른 특징이 대신해 중요도가 작게 나올 수 있으므로, 0 근처라고 쓸모없는 특징이라고 단정하지 않는다.")
GUIDE["11_"] = ("장면별 정답률",
                "장면 라벨(annotations.scene, 해석 전용·모델 입력 아님)과 실제 라벨로 묶은 칸마다 바깥 Test 예측 중 맞힌 비율이다 "
                "(_fail = 실패를 실패라고 맞힌 비율, _success = 성공을 성공이라고 맞힌 비율). 막대 하나가 모델 하나다. "
                "막대 색이 8개뿐이라 모델 → 에피소드 번호 기준선 → 단일 특징 순으로 8개까지만 그렸다(전체 값은 scene_results.csv).")
GUIDE["07_"] = (GUIDE["07_"][0], GUIDE["07_"][1] + " 막대 색이 8개뿐이라 모델 → 에피소드 번호 기준선 → 단일 특징 순으로 8개까지만 그렸다.")
GUIDE_00_STRICT5 = (
    "Strict5 특징을 재는 위치",
    "대표 성공(왼쪽)·실패(오른쪽) 에피소드 1개씩의 시간 흐름이다. 배경 색 띠는 김세민 구간 분할(approach·grasp·lift·carry_right·place·retreat)이다. "
    "1행: 손 닫힘 정도(손 6관절 |각도| 평균), 검은 직선 = lift 구간 닫힘의 1차 회귀(기울기 = lift_closure_slope), "
    "세로 점선 = 놓은 시점 release_i. 2행: 명령−측정 팔 관절 오차(검은 부분 = approach 구간, 그 표준편차 = approach_track_err_std). "
    "3행: 네 손가락 각도의 표준편차(검은 부분 = grasp+lift, 그 평균 = finger_sync). 4행: 손바닥 y속도(검은 부분 = carry_right, 그 평균 = carry_right_vy_mean). "
    "5행: 손바닥 각속도(검은 부분 = release_i부터 약 0.4초 = 30 fps 12프레임·9.3 Hz 4프레임, 그 최댓값 = post_release_omega_max, 놓은 뒤 값). "
    "각 칸 왼쪽 위 숫자가 그 에피소드의 특징값이다. 오른팔(sim)은 손바닥 y 부호를 바꾼 작업 팔 기준 좌표다.")


def fill_guides(n, k, n_rep):
    """그림 설명의 {n}(에피소드 수)·{ts}(Test 크기)·{k}·{nr}(반복)·{ne}(바깥 평가 수)를 채운다."""
    from training.nested import size_text
    vals = dict(n=n, ts=size_text(n, k), k=k, nr=n_rep, ne=k * n_rep)
    return {key: (t.format(**vals), g.format(**vals)) for key, (t, g) in GUIDE.items()}


def inner_loop_text(cfg, sp, n):
    from training.nested import train_text
    tuned = [m for m in cfg["models"] if m.get("grid")]
    if not tuned:
        return "없음 — 모든 모델의 설정이 고정이라 하이퍼파라미터를 고르지 않는다."
    names = ", ".join(f"{m['key']}({'·'.join(m['grid'])})" for m in tuned)
    return (f"바깥 학습 {train_text(n, sp['outer_n_splits'])}개 안에서만 {sp['inner_n_splits']}-fold로 {names}를 고른다. "
            "격자가 없는 모델은 안쪽 루프가 없다.")


GLOSSARY_EXTRA = [
    ("반복 중첩 교차검증", "바깥 루프로 Test 자리를 돌려 성능을 재고, 안쪽 루프로 바깥 학습 데이터 안에서만 하이퍼파라미터를 고르는 방식. 바깥 루프를 seed를 바꿔 여러 번 반복한다."),
    ("바깥 루프", "에피소드 전체를 층화 k묶음으로 나눠, 1묶음을 Test로 두고 나머지로 학습하기를 k번. 이것을 R번 반복 = 바깥 평가 k×R번(수치는 2.2절)."),
    ("안쪽 루프", "바깥 학습 데이터만 다시 몇 묶음으로 나눠 격자가 있는 모델의 하이퍼파라미터(예: 로지스틱 C)를 고른다. 바깥 Test는 선택에 전혀 쓰지 않는다."),
    ("실패 유형 라벨", "real(1차): 김재훈 영상 관찰 기록으로 정한 실패 21개의 유형(data/annotations/failure_types.csv). sim(2차)에는 없다. 결과 해석용이며 모델 입력이 아니다."),
    ("장면 라벨", "sim(2차): 에피소드 3~24 = 장면 A(빨간 큐브), 25~ = 장면 B(초록 큐브)(data/annotations/sim_scene.csv). 결과 해석용이며 모델 입력이 아니다."),
    ("L1 로지스틱", "계수 절댓값 합에 벌점을 주는 로지스틱 회귀. 쓸모가 적은 특징의 계수를 정확히 0으로 만든다(특징 선택 효과). C가 작을수록 0이 많다."),
    ("작업 팔 기준 좌표", "sim은 오른팔이 일한다. 손바닥 y의 부호를 바꿔 real 왼팔과 같은 방향 뜻(음수 = 몸 가운데 쪽)으로 맞춘 좌표."),
    ("순열 중요도", "학습된 모델은 그대로 두고 Test에서 특징 하나의 값만 에피소드끼리 섞었을 때 AUC가 얼마나 떨어지는지. 많이 떨어질수록 모델이 그 특징에 의존한다."),
    ("정규화 QDA (reg_qda)", "실패·성공 각각을 다변량 정규분포로 보고, 클래스마다 공분산을 따로 둔다(경계가 곡선). reg_param으로 공분산을 단위행렬 쪽으로 줄여 표본이 적을 때 안정시킨다."),
    ("가우시안 나이브 베이즈 (gaussian_nb)", "클래스마다 특징별 정규분포를 두고, 특징끼리 서로 독립이라고 가정해 확률을 곱한다. 점수 = 성공일 확률."),
    ("랜덤 포레스트 (random_forest)", "부트스트랩 표본과 무작위 특징 후보로 만든 결정나무 300개의 확률 평균. 점수 = 나무들의 성공 확률 평균."),
    ("엑스트라 트리 (extra_trees)", "랜덤 포레스트와 비슷하지만 나무를 나누는 기준값까지 무작위로 뽑는 숲. 나무끼리 덜 닮아 분산이 줄어드는 대신 개별 나무는 거칠다."),
]


def nested_glossary(n, k, n_rep, maj, has_types):
    """pdf_report.GLOSSARY 중 고정 분할 기준 문구(20번·40개·고정 5-fold·4-fold SVM)를 이 실행 값으로 바꾼다."""
    over = {
        "반복 CV AUC": f"바깥 분할을 {n_rep}번 바꿔 반복하고, 반복마다 {n}개 Test 예측을 모아 AUC를 계산한 것. 중앙값 = 대표값, [5%, 95%] = 분할 운에 따른 흔들림 범위.",
        "앞→뒤 / 뒤→앞": f"{n}개를 에피소드 번호 순으로 앞 {n // 2}개·뒤 {n - n // 2}개로 나눠 한쪽으로 학습하고 다른 쪽을 평가. 수집 순서가 바뀌어도 통하는지 점검.",
        "기준선": f"비교용 최소 성능. '전부 {maj}{'으로' if maj == '성공' else '로'} 찍기'(다수 클래스)와 '에피소드 번호만 쓰기'(진단용, 실제 입력 금지). 번호 기준선보다 낮으면 순서 정보보다도 약하다는 뜻.",
        "중첩 격자탐색": "격자가 있는 모델의 하이퍼파라미터를 바깥 학습 데이터 안에서만 다시 나눠 고르는 방식(안쪽 루프). 평가 데이터가 선택에 새지 않게 한다.",
    }
    drop = {"고정 5-fold"}
    return [(t, over.get(t, d)) for t, d in R.GLOSSARY if t not in drop]


def build_nested(run_dir, rec, out_path=None):
    cfg = rec["input_config"]
    reg_font, bold_font, font_note = R.register_fonts()
    R.SAFE_MODE["on"] = font_note.startswith("CID")
    S = R.styles(reg_font, bold_font)
    summary = pd.read_csv(run_dir / "summary.csv", encoding="utf-8-sig", float_precision="round_trip")
    diffs = pd.read_csv(run_dir / "repeated_cv_auc_differences.csv", encoding="utf-8-sig")
    diag = pd.read_csv(run_dir / "features" / "feature_diagnostics.csv", encoding="utf-8-sig")
    types = pd.read_csv(run_dir / "failure_type_results.csv", encoding="utf-8-sig")
    interp = R.parse_interpretation(run_dir / "interpretation.md")
    alln = pd.read_csv(run_dir / "features" / "all_features.csv", encoding="utf-8-sig")
    maj = "성공" if (alln.label == 1).sum() > (alln.label == 0).sum() else "실패"   # DummyClassifier most_frequent(동수면 0=실패)
    maj_txt = f"'{maj}'" + ("이라고" if maj == "성공" else "라고")
    ann_cfg = cfg.get("annotations", {})
    has_types = bool(ann_cfg.get("failure_types"))

    def name(e):
        return f"기준선: 전부 {maj_txt} 찍기" if e == "baseline__majority_class" else nice_name(e)
    W = A4[0] - 36 * mm
    sp, data = cfg["split"], rec["data"]
    models = [m["key"] for m in cfg["models"]]
    feats = rec["what_was_analyzed"]["features"]
    n_eval = sp["outer_n_splits"] * sp["outer_n_repeats"]
    n_all, k_out, n_rep = int(data["total"]), int(sp["outer_n_splits"]), int(sp["outer_n_repeats"])
    from training.nested import size_text, train_text
    ts, tr_n = size_text(n_all, k_out), train_text(n_all, k_out)
    G = fill_guides(n_all, k_out, n_rep)
    F = []

    F += [P(f"실험 보고서 · {escape(cfg['experiment_name'].split('__')[0])}", S["title"]),
          P(md_inline(cfg["experiment_name"]), S["sub"]),
          P(f"실행 {rec['run_id']} · 보고서 생성 {datetime.now():%Y-%m-%d %H:%M} · 설정 파일 {escape(rec['config_file'])}", S["sub"]),
          Spacer(1, 6), P("1. 한눈에 보기", S["h1"])]
    F += lines_to_flow(interp["한눈에 보기"], S) if "한눈에 보기" in interp else [P("해석 미작성.", S["body"])]
    best = summary[summary.kind == "model"].sort_values("rep_auc_median", ascending=False).iloc[0]
    ep = summary[summary.entry.str.startswith("baseline__episode_number")]
    box = (f"<b>핵심 숫자</b> · 최고 모델 <b>{escape(best.entry)}</b>: AUC <b>{best.rep_auc_median:.3f}</b> "
           f"[{best.rep_auc_p05:.3f}, {best.rep_auc_p95:.3f}], Test {ts}개 정확도는 Test 구성에 따라 "
           f"<b>{best.outer_acc_min:.2f} ~ {best.outer_acc_max:.2f}</b>")
    if len(ep):
        box += f" · 에피소드 번호 기준선 AUC {ep.iloc[0].rep_auc_median:.3f} · 무작위 0.500"
    F.append(P(box, S["box"]))

    F.append(P("2. 무엇을 했나", S["h1"]))
    F += [P("2.1 목적", S["h2"]), P(md_inline(cfg["description"]), S["body"])]
    F.append(P("2.2 데이터와 분할 — 반복 중첩 교차검증", S["h2"]))
    c = data["counts"]
    dsd = data.get("dataset") or dict(domain="real", data_root="dataset/26_2_machinelearning_1st_data_real",
                                       manifest=None, arm_setting="left")
    fps_txt = ", ".join(f"{v:g}" for v in data.get("fps_loader_values", [])) or "기록 없음"
    arm_txt = ", ".join(f"{a} {n}개" for a, n in (data.get("arm_counts") or {}).items()) or "기록 없음"
    fail_lo = c["fail"] // k_out
    fail_hi = -(-c["fail"] // k_out)
    F.append(table([["단계", "내용"],
                    ["데이터", f"{dsd['domain']} · {dsd['data_root']} · 목록 {dsd.get('manifest') or 'data/splits(development+test)'} · "
                             f"작업 팔 설정 {dsd['arm_setting']} → {arm_txt} · 기록 간격(1/중앙 Δtimestamp) {fps_txt} Hz"],
                    ["전체", f"{data['total']}개(실패 {c['fail']} / 성공 {c['success']}), 제외 {len(data['skipped'])}개"
                              + "".join(f" · {x['episode_id']}: {x.get('status_reason', '')}" for x in data["skipped"])],
                    ["바깥 루프(평가)", f"{n_all}개를 실패·성공 비율을 유지해 {k_out}묶음({ts}개씩, 실패 "
                                      f"{fail_lo if fail_lo == fail_hi else f'{fail_lo}~{fail_hi}'}개)으로 나눈다. "
                                      f"1묶음을 Test, 나머지 {tr_n}개를 학습으로 쓰기를 {k_out}번 → 모든 에피소드가 Test 1번."],
                    ["반복", f"묶는 방식을 seed {sp['seed']}부터 바꿔 {sp['outer_n_repeats']}번 → 바깥 평가 {n_eval}번, 에피소드마다 Test {sp['outer_n_repeats']}번."],
                    ["안쪽 루프(선택)", inner_loop_text(cfg, sp, n_all)],
                    ["기록", "어떤 에피소드가 언제 Test였는지: outer_splits.csv, 모델별 outer_test_assignments.csv"]],
                   S, [0.2 * W, 0.8 * W]))
    if has_types:
        F.append(P("2.3 실패 유형 라벨(영상 관찰, 해석 전용)", S["h2"]))
        ann = pd.read_csv(PROJECT_ROOT / ann_cfg["failure_types"], encoding="utf-8-sig")
        rows = [["유형", "뜻", "에피소드"]]
        for t, g in ann.groupby("failure_type", sort=False):
            rows.append([t, TYPE_KO.get(t, t), " ".join(f"{int(e):02d}" for e in sorted(g.ep_no))])
        F.append(table(rows, S, [0.25 * W, 0.3 * W, 0.45 * W]))
        F.append(P("출처: docs/analysis/fail_observation.md(김재훈, 2026-12-02) 2절. 육안 판단이라 경계가 애매한 사례가 있다(01, 15, 28).", S["cap"]))
    elif ann_cfg.get("scene"):
        F.append(P("2.3 장면 라벨(해석 전용) — 이 데이터에는 실패 유형 라벨이 없다", S["h2"]))
        sc = pd.read_csv(PROJECT_ROOT / ann_cfg["scene"], encoding="utf-8-sig")
        used = set(alln.ep_no.astype(int))
        rows = [["장면", "라벨", "분석 개수", "에피소드(괄호 = 특징 계산 실패로 제외)"]]
        for (scn, lab), g in sc.groupby(["scene", "label"]):
            eps = sorted(int(e) for e in g.ep_no)
            rows.append([scn, "성공" if lab == 1 else "실패", sum(e in used for e in eps),
                         " ".join(f"{e:02d}" if e in used else f"({e:02d})" for e in eps)])
        F.append(table(rows, S, [0.1 * W, 0.1 * W, 0.08 * W, 0.72 * W]))
        F.append(P(md_inline(f"출처: `{ann_cfg['scene']}` (basis 열). 실패 유형 대신 장면×라벨별 정답률을 낸다(3.2절). 모델 입력이 아니다. 제외 사유는 2.2절 표."), S["cap"]))
    else:
        F.append(P("2.3 해석용 라벨 — 없음", S["h2"]))
    F.append(P("2.4 사용한 특징", S["h2"]))
    rows = [["특징 이름", "쉬운 설명", "계산식", "태그·단위"]] + \
        [[n, d.get("plain", "-"), d["definition"], f"{d['tag']} · {d['unit']}"] for n, d in feats.items()]
    F.append(table(rows, S, [0.22 * W, 0.36 * W, 0.30 * W, 0.12 * W]))
    fig_dir = run_dir / "figures"
    ex = sorted(fig_dir.glob("00_*.png"))
    if ex:
        g0 = GUIDE_00_STRICT5 if "strict5" in ex[0].name else G["00_"]
        F.append(KeepTogether([image(ex[0], W), P(f"<b>그림 0. {g0[0]}</b> — {g0[1]}", S["cap"])]))
    F.append(P("2.5 모델과 비교 대상", S["h2"]))
    mf = rec["what_was_analyzed"].get("model_features", {})
    rows = [["모델(key)", "종류", "설정", "하이퍼파라미터 선택", "특징"]]
    for m in cfg["models"]:
        pr = ", ".join(f"{k}={v}" for k, v in m.get("parameters", {}).items())
        g = ("격자 " + ", ".join(f"{k}∈{v}" for k, v in m["grid"].items()) + f" / 안쪽 {sp['inner_n_splits']}-fold") if m.get("grid") else "고정(탐색 없음)"
        fn = mf.get(m["key"], m.get("feature_names", cfg["feature_names"]))
        rows.append([m["key"], m["name"], pr, g, f"{len(fn)}개: " + ", ".join(fn)])
    F.append(table(rows, S, [0.19 * W, 0.16 * W, 0.20 * W, 0.17 * W, 0.28 * W]))
    F.append(P(f"비교 대상: 특징 하나만 쓴 로지스틱(각 특징), 전부 '{maj}'{'으로' if maj == '성공' else '로'} 찍는 기준선(다수 클래스), 에피소드 번호만 쓴 로지스틱(진단용, 실제 입력 금지).", S["cap"]))
    for m in cfg["models"]:
        hp = run_dir / m["key"] / "chosen_hyperparameters_by_outer_fold.csv"
        if hp.exists():
            h = pd.read_csv(hp, encoding="utf-8-sig")
            cnt = h.drop(columns=["repeat", "outer_fold"]).astype(str).value_counts()
            txt = ", ".join(f"({', '.join(f'{c}={v}' for c, v in zip(cnt.index.names, ix))}) {n}번" for ix, n in cnt.items())
            F.append(P(md_inline(f"`{m['key']}`가 바깥 평가 {n_eval}번에서 고른 값: {txt}"), S["cap"]))
    F.append(P("2.6 평가 방법", S["h2"]))
    for s in [f"<b>주 지표 — AUC</b>: 반복 1번마다 {n_all}개 Test 예측을 모아 AUC 1개 → {n_rep}개의 중앙값과 5~95% 범위.",
              f"<b>Test 구성에 따른 흔들림</b>: 바깥 Test 묶음({ts}개) 하나하나의 정확도·AUC 분포({n_eval}개).",
              ("<b>실패 유형별 정답률</b>: 유형마다 바깥 Test 예측 중 맞힌 비율." if has_types else "")
              + (" <b>장면별 정답률</b>: 장면×라벨 묶음마다 맞힌 비율." if ann_cfg.get("scene") else ""),
              f"<b>순서 편향 점검</b>: {n_all}개를 번호 순 앞 {n_all // 2}/뒤 {n_all - n_all // 2}로 나눠 앞→뒤, 뒤→앞.",
              "<b>임계값</b>: model.predict 그대로(로지스틱 확률 0.5, LDA 사후확률 0.5, SVM 결정값 0). 결과를 보고 바꾸지 않는다."]:
        F.append(P(s, S["bullet"], bulletText="•"))

    F.append(PageBreak())
    F.append(P("3. 결과", S["h1"]))
    F.append(P("3.1 성능 비교", S["h2"]))
    rows = [["항목", "AUC 중앙값\n[5%, 95%]", "균형\n정확도", "실패\n재현율", f"Test {ts}개 정확도\n중앙값 [최저, 최고]", "앞→뒤\nAUC", "뒤→앞\nAUC"]]
    for _, r in summary.iterrows():
        rows.append([name(r.entry), f"{r.rep_auc_median:.3f} [{r.rep_auc_p05:.3f}, {r.rep_auc_p95:.3f}]",
                     f3(r.rep_balacc_median), f3(r.rep_failure_recall_median),
                     f"{r.outer_acc_median:.3f} [{r.outer_acc_min:.3f}, {r.outer_acc_max:.3f}]",
                     f3(r.half_front_to_back_auc), f3(r.half_back_to_front_auc)])
    F.append(table(rows, S, [0.27 * W, 0.17 * W, 0.09 * W, 0.09 * W, 0.2 * W, 0.09 * W, 0.09 * W]))
    F.append(P(f"AUC·균형정확도·실패 재현율은 반복 {n_rep}번 각각에서 {n_all}개 Test 예측으로 계산한 값의 중앙값.", S["cap"]))
    if has_types:
        F.append(P("3.2 실패 유형별 정답률", S["h2"]))
        ents = [c for c in types.columns if c not in ("failure_type", "n_episodes")]
        rows = [["유형", "개수"] + [name(e) for e in ents]]
        for _, r in types.iterrows():
            rows.append([TYPE_KO.get(r.failure_type, r.failure_type), int(r.n_episodes)] + [f3(r[e]) for e in ents])
        F.append(table(rows, S, [0.2 * W, 0.07 * W] + [0.73 * W / len(ents)] * len(ents)))
        F.append(P("실패 유형 행 = 그 유형의 실패를 '실패'라고 맞힌 비율, 성공 행 = 성공을 '성공'이라고 맞힌 비율. 개수가 적어 대략적인 경향만 본다.", S["cap"]))
    sc_path = run_dir / "scene_results.csv"
    if sc_path.exists():
        st = pd.read_csv(sc_path, encoding="utf-8-sig")
        ents_s = [c for c in st.columns if c not in ("scene_group", "n_episodes")]
        F.append(P(("장면별 정답률(장면 라벨은 해석 전용)" if has_types else "3.2 장면별 정답률(장면 라벨은 해석 전용)"),
                   S["h3"] if ("h3" in S and has_types) else S["h2"]))
        for i in range(0, len(ents_s), 6):                         # 열이 많으면 6개씩 나눠 표를 만든다
            part = ents_s[i:i + 6]
            rows = [["장면_라벨", "개수"] + [name(e) for e in part]]
            for _, r in st.iterrows():
                rows.append([r.scene_group, int(r.n_episodes)] + [f3(r[e]) for e in part])
            F.append(table(rows, S, [0.16 * W, 0.07 * W] + [0.77 * W / len(part)] * len(part)))
        F.append(P("_fail 행 = 그 장면의 실패를 '실패'라고 맞힌 비율, _success 행 = 성공을 '성공'이라고 맞힌 비율(바깥 Test 예측 전체, "
                   f"예측 수 = 에피소드 수 × {n_rep}).", S["cap"]))
    F.append(P("3.3 모델끼리 차이가 있는가", S["h2"]))
    rows = [["A", "B", "A−B 중앙값", "5%~95%", "판정"]] + \
        [[name(r.A), name(r.B), f3(r["median"], True), f"{f3(r.p05, True)} ~ {f3(r.p95, True)}", r.verdict] for _, r in diffs.iterrows()]
    F.append(table(rows, S, [0.24 * W, 0.28 * W, 0.12 * W, 0.17 * W, 0.19 * W]))
    F.append(P(f"같은 바깥 분할 {n_rep}번에서 반복마다 AUC 차이를 구했다. 범위가 0을 포함하면 '어느 쪽이 낫다고 말할 수 없음'.", S["cap"]))
    F.append(P(f"3.4 특징 진단({n_all}개)", S["h2"]))
    rows = [["특징", "성공 중앙값", "실패 중앙값", "AUC\nP(성공>실패)", "MWU p", "번호 상관 ρ", "번호 편향\n검토 필요"]] + \
        [[r.feature, f"{r.median_success:.4f}", f"{r.median_fail:.4f}", f3(r.auc_raw_P_success_gt_fail), f"{r.mwu_p_dev:.4f}",
          f"{r.spearman_ep_no_all48:+.2f}", "예" if r.review_needed else "아니오"] for _, r in diag.iterrows()]
    F.append(table(rows, S, [0.27 * W, 0.11 * W, 0.11 * W, 0.12 * W, 0.09 * W, 0.14 * W, 0.16 * W]))
    cs = run_dir / "coefficient_sign_stability.csv"
    sec_no = 5
    if cs.exists():
        ct = pd.read_csv(cs, encoding="utf-8-sig")
        n_out = int(ct.n_outer.iloc[0])
        F.append(P(f"3.{sec_no} 계수 안정성(어떤 특징이 어느 쪽으로 작용하나)", S["h2"]))
        rows = [["모델", "특징", f"같은 부호\n(/{n_out})", "계수 중앙값\n[5%, 95%]", "최종 모델\n계수", "방향"]]
        for _, r in ct.iterrows():
            nz = r.n_positive + r.n_negative
            rows.append([r.model, r.feature, f"{r.n_same_sign_max}/{n_out}" + (f"\n(0 아님 {nz})" if nz < n_out else ""),
                         f"{r.coef_median:+.3f} [{r.coef_p05:+.3f}, {r.coef_p95:+.3f}]", f"{r.final_model_coef:+.3f}", r.direction])
        F.append(table(rows, S, [0.22 * W, 0.28 * W, 0.09 * W, 0.2 * W, 0.09 * W, 0.12 * W]))
        F.append(P(f"표준화 계수(StandardScaler 뒤). 양수 = 그 특징 값이 클수록 성공 쪽, 음수 = 클수록 실패 쪽. 바깥 평가 {n_out}번마다 "
                   "다시 학습한 모델의 계수이며, 같은 부호 횟수가 많을수록 방향이 학습 데이터 구성에 흔들리지 않는다. "
                   "'0 아님 N' = 계수가 0이 아닌 횟수(L1에서 0이 생길 때만 표시).", S["cap"]))
        zp = run_dir / "coefficient_zero_summary.csv"
        if zp.exists():
            z = pd.read_csv(zp, encoding="utf-8-sig").drop_duplicates("model")
            z = z[z.n_outer_all_coef_zero > 0]
            txt = ", ".join(f"{r.model} {r.n_outer_all_coef_zero}/{r.n_outer}번" for _, r in z.iterrows())
            F.append(P("모든 계수가 0인 바깥 평가: " + (txt if txt else "없음"), S["cap"]))
        sec_no += 1
    pi = run_dir / "permutation_importance.csv"
    if pi.exists():
        pt = pd.read_csv(pi, encoding="utf-8-sig")
        n_out = int(pt.n_outer.iloc[0])
        F.append(P(f"3.{sec_no} 순열 중요도(모델이 어느 특징에 기대나)", S["h2"]))
        rows = [["모델", "특징", "AUC 감소\n평균", "중앙값\n[5%, 95%]", "최소~최대", f"감소>0 / =0 / <0\n(/{n_out})"]]
        for _, r in pt.iterrows():
            rows.append([r.model, r.feature, f"{r.auc_drop_mean:+.3f}",
                         f"{r.auc_drop_median:+.3f} [{r.auc_drop_p05:+.3f}, {r.auc_drop_p95:+.3f}]",
                         f"{r.auc_drop_min:+.3f}~{r.auc_drop_max:+.3f}",
                         f"{r.n_drop_positive} / {r.n_drop_zero} / {r.n_drop_negative}"])
        F.append(table(rows, S, [0.22 * W, 0.26 * W, 0.09 * W, 0.18 * W, 0.12 * W, 0.13 * W]))
        F.append(P(f"바깥 평가 {n_out}번마다, 학습된 모델은 그대로 두고 바깥 Test({ts}개)에서 특징 하나의 값만 섞어 AUC가 떨어진 양(섞기 10번 평균). "
                   "양수가 클수록 모델이 그 특징에 기댄다. Test가 작아 값이 거칠고, 상관된 특징은 서로 대신해 작게 나올 수 있다.", S["cap"]))
        sec_no += 1
    F.append(P(f"3.{sec_no} 에피소드별 결과", S["h2"]))
    m0 = models[0]
    er = pd.read_csv(run_dir / m0 / "episode_test_error_rate.csv", encoding="utf-8-sig")
    hard = er[er.error_rate >= 0.5].sort_values(["label", "ep_no"])
    if len(hard):
        txt = ", ".join(f"{'실패' if r.label == 0 else '성공'} {int(r.ep_no):02d}"
                        f"{'(' + TYPE_KO.get(r.failure_type, r.failure_type) + ')' if (r.label == 0 and has_types) else ''} {r.error_rate:.0%}"
                        for _, r in hard.iterrows())
        F.append(P(md_inline(f"`{m0}`가 Test일 때 {n_rep}번 중 절반 이상 틀린 에피소드: {txt}."), S["body"]))
    fo = pd.read_csv(run_dir / m0 / "outer_metrics.csv", encoding="utf-8-sig")
    lo, hi = fo.loc[fo.accuracy.idxmin()], fo.loc[fo.accuracy.idxmax()]
    F.append(P(md_inline(f"같은 `{m0}`라도 Test 묶음에 따라: 가장 낮을 때 정확도 {lo.accuracy:.3f}"
                         f"(반복 {int(lo['repeat'])}, fold {int(lo.outer_fold)}, Test 에피소드 {lo.test_ep_nos}), "
                         f"가장 높을 때 {hi.accuracy:.3f}(반복 {int(hi['repeat'])}, fold {int(hi.outer_fold)}, Test 에피소드 {hi.test_ep_nos})."), S["body"]))

    F.append(PageBreak())
    F.append(P("4. 시각화와 읽는 법", S["h1"]))
    k = 1
    for pth in sorted(fig_dir.glob("*.png")):
        if pth.name.startswith("00_") or (pth.name.startswith("07_") and not has_types):
            continue
        title, guide = G.get(pth.name[:3], (pth.stem, ""))
        if pth.name.startswith("03_") and ann_cfg.get("scene"):
            guide += " 이 데이터에서는 이 점선이 장면 A(3~24번)/B(25번~) 경계와 같다."
        if pth.name.startswith(("01_", "08_")):
            title += f" — {pth.stem.split('__')[-1]}"
        w = 0.62 * W if pth.name.startswith("04_") else W
        F.append(KeepTogether([image(pth, w), P(f"<b>그림 {k}. {escape(title)}</b> — {guide}", S["cap"])]))
        k += 1

    F.append(PageBreak())
    F.append(P("5. 해석", S["h1"]))
    sec = [s for s in interp if s != "한눈에 보기"]
    if not sec:
        F.append(P("해석 미작성.", S["body"]))
    for s in sec:
        F.append(P(escape(s), S["h2"]))
        F += lines_to_flow(interp[s], S)
    F.append(P("6. 실행 전에 적어 둔 예측(사전 등록)", S["h1"]))
    for kk, v in cfg["preregistration"].items():
        F.append(P(md_inline(f"**{kk}**: {v}"), S["bullet"], bulletText="•"))
    F.append(P("7. 용어 풀이", S["h1"]))
    F.append(table([["용어", "뜻"]] + [list(g) for g in GLOSSARY_EXTRA + nested_glossary(n_all, k_out, n_rep, maj, has_types)],
                   S, [0.2 * W, 0.8 * W]))
    F.append(P("8. 재현과 파일 위치", S["h1"]))
    rel = str(run_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
    for s in [f"다시 실행: `py -3.13 src/run_experiment.py {rec['config_file']}` (저장소 루트에서, 새 run 폴더가 생김)",
              f"결과 폴더: `{rel}/` — comparison.md, experiment_config.json, summary.csv, failure_type_results.csv"
              + (", scene_results.csv" if sc_path.exists() else "") + ", outer_splits.csv, features/episode_meta.csv, 모델별 폴더, figures/",
              f"이 보고서 다시 만들기: `py -3.13 src/make_report.py {rel}`",
              f"실행 환경: Python {rec['environment']['python']}, scikit-learn {rec['environment']['scikit_learn']} · 실행 시간 {rec['elapsed_seconds']}초 · 글꼴 {font_note}"]:
        F.append(P(md_inline(s), S["bullet"], bulletText="•"))

    R.REPORT_DIR.mkdir(exist_ok=True)
    out_path = Path(out_path) if out_path else R.REPORT_DIR / f"{cfg['experiment_name']}__{rec['run_id']}.pdf"

    def footer(c, d):
        c.saveState()
        c.setFont(reg_font, 7.5)
        c.setFillColor(R.MUTED)
        c.drawString(18 * mm, 10 * mm, R.safe(f"{cfg['experiment_name']} · {rec['run_id']}"))
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}")
        c.restoreState()

    SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title=cfg["experiment_name"], author="CLAUDE pipeline").build(F, onFirstPage=footer, onLaterPages=footer)
    return out_path
