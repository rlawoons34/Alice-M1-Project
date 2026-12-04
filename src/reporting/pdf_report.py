"""실험 1회(run 폴더)를 PDF 보고서로 만든다. 보고서만 읽어도 '무엇을, 어떻게, 결과는'을 설명할 수 있게 쓴다.
- 숫자·표·그림은 run 폴더의 파일에서 자동으로 채운다(손으로 옮겨 적지 않는다).
- 해석은 run 폴더의 interpretation.md(결과를 본 뒤 작성)에서 가져온다. 없으면 '해석 미작성'으로 표시한다.
- 글꼴: Windows 맑은 고딕(임베드) → 나눔고딕 → reportlab 내장 한글 CID 글꼴 순으로 찾는다."""
import json
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from experiment.paths import PROJECT_ROOT

REPORT_DIR = PROJECT_ROOT / "report"
INK, MUTED, LINE, HEAD_BG = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#cccccc"), colors.HexColor("#f0f0f0")

FONT_CANDIDATES = [
    ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"),
    ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
    ("/Library/Fonts/NanumGothic.ttf", "/Library/Fonts/NanumGothicBold.ttf"),
]


def register_fonts():
    """반환: (본문 글꼴 이름, 굵은 글꼴 이름, 설명). <b> 태그가 동작하도록 글꼴 가족도 등록한다."""
    from reportlab.lib.fonts import addMapping
    for reg, bold in FONT_CANDIDATES:
        if Path(reg).exists():
            pdfmetrics.registerFont(TTFont("KR", reg))
            pdfmetrics.registerFont(TTFont("KR-B", bold if Path(bold).exists() else reg))
            pdfmetrics.registerFontFamily("KR", normal="KR", bold="KR-B", italic="KR", boldItalic="KR-B")
            return "KR", "KR-B", f"TTF 임베드: {Path(reg).name}"
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    name = "HYGothic-Medium"
    pdfmetrics.registerFont(UnicodeCIDFont(name))
    for b, i in ((0, 0), (1, 0), (0, 1), (1, 1)):
        addMapping(name, b, i, name)
    return name, name, "CID(HYGothic-Medium, 뷰어 글꼴로 표시)"


SAFE_MODE = {"on": False}   # CID 대체 글꼴일 때 없는 기호를 바꿔 쓴다
_SAFE = {"·": "/", "−": "-", "—": "-", "–": "-", "≥": ">=", "≤": "<=", "∈": " in ", "×": "x", "…": "...", "∼": "~"}


_ALWAYS = {"−": "-", "‖": "||", "₂": "2"}   # 맑은 고딕에도 글리프가 없어 빈칸으로 나오는 기호(2026-12-03 렌더링 확인)


def safe(text):
    for a, b in _ALWAYS.items():
        text = text.replace(a, b)
    if not SAFE_MODE["on"]:
        return text
    for a, b in _SAFE.items():
        text = text.replace(a, b)
    return text


def P(text, style, **kw):
    return Paragraph(safe(text), style, **kw)


def styles(reg_font, bold_font):
    base = dict(fontName=reg_font, textColor=INK, wordWrap="CJK", alignment=TA_LEFT)
    return dict(
        title=ParagraphStyle("t", fontSize=17, leading=23, fontName=bold_font, textColor=INK, wordWrap="CJK", spaceAfter=4),
        sub=ParagraphStyle("s", fontSize=9, leading=13, **{**base, "textColor": MUTED}),
        h1=ParagraphStyle("h1", fontSize=13.5, leading=19, fontName=bold_font, textColor=INK, wordWrap="CJK", spaceBefore=10, spaceAfter=5),
        h2=ParagraphStyle("h2", fontSize=11, leading=15, fontName=bold_font, textColor=INK, wordWrap="CJK", spaceBefore=7, spaceAfter=3),
        body=ParagraphStyle("b", fontSize=9.5, leading=14.5, spaceAfter=3, **base),
        bullet=ParagraphStyle("bl", fontSize=9.5, leading=14.5, leftIndent=11, bulletIndent=2, spaceAfter=2, **base),
        cap=ParagraphStyle("c", fontSize=8.5, leading=12.5, spaceAfter=6, **{**base, "textColor": MUTED}),
        cell=ParagraphStyle("cell", fontSize=7.8, leading=10.5, **base),
        cellb=ParagraphStyle("cellb", fontSize=7.8, leading=10.5, fontName=bold_font, textColor=INK, wordWrap="CJK"),
        box=ParagraphStyle("box", fontSize=9.5, leading=14.5, backColor=colors.HexColor("#f5f7fa"), borderColor=LINE,
                           borderWidth=0.6, borderPadding=7, spaceBefore=4, spaceAfter=10, **base),
    )


def md_inline(text):
    t = escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<font color='#444444'>\1</font>", t)


def table(rows, S, widths, header=True):
    data = [[P(md_inline(str(c)), S["cellb"] if (header and i == 0) else S["cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    t.setStyle(TableStyle(st))
    return t


def image(path, width):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * h / w)


def parse_interpretation(path):
    """'## 제목' 단위로 나눈다. 반환: {제목: [줄...]}"""
    if not path.exists():
        return {}
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur is not None and line.strip():
            out[cur].append(line.rstrip())
    return out


def lines_to_flow(lines, S):
    flow = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("- "):
            flow.append(P(md_inline(s[2:]), S["bullet"], bulletText="•"))
        else:
            flow.append(P(md_inline(s), S["body"]))
    return flow


def nice_name(entry):
    if entry.startswith("single__"):
        return f"{entry[8:]} 하나만 쓴 로지스틱"
    if entry == "baseline__majority_class":
        return "기준선: 전부 '성공'이라고 찍기"
    if entry.startswith("baseline__episode_number"):
        return "기준선(진단용): 에피소드 번호만 사용"
    return entry


def f3(x, signed=False):
    try:
        return f"{float(x):+.3f}" if signed else f"{float(x):.3f}"
    except (TypeError, ValueError):
        return "-"


FIGURE_GUIDE = {
    "00_": ("특징을 재는 위치",
            "대표 성공(왼쪽)·실패(오른쪽) 에피소드 1개씩의 시간 흐름이다. 위: 손가락 쥠 정도, 가운데: 쥐었을 때 대비 손바닥 높이, "
            "아래: 손바닥 좌우(y) 속도. 회색 구간(잡기 완료~손 열림 시작)이 운반 구간이다. 놓기 상대 높이는 회색 구간 끝의 화살표 길이, "
            "운반 y속도는 회색 구간 안 y속도의 평균(검은 가로선)이다."),
    "01_": ("두 특징 산점도와 모델의 경계",
            "점 하나가 에피소드 하나다. 파란 원 = 성공, 주황 X = 실패, 빈 사각형 = Test 8개. 점선이 모델이 성공/실패를 가르는 경계이고 "
            "배경 색은 모델이 그 영역을 어느 쪽으로 판단하는지다(파랑 = 성공 쪽). 검은 동그라미는 교차검증에서 틀린 에피소드이고, "
            "라벨의 S/F는 실제 성공/실패, 숫자는 에피소드 번호, T는 Test다. 경계가 성공·실패를 깔끔히 가르지 못할수록 특징이 약한 것이다."),
    "02_": ("라벨별 특징값 분포",
            "실패와 성공에서 각 특징값이 어떻게 퍼져 있는지 보여 준다. 상자 = 가운데 50%, 굵은 선 = 중앙값. 두 상자가 많이 겹칠수록 "
            "그 특징만으로는 구분이 어렵다. 오른쪽 빈 사각형은 Test 에피소드다."),
    "03_": ("수집 순서 편향 점검",
            "가로축이 에피소드 번호(수집 순서)다. 실패가 앞쪽 번호에 몰려 있으므로, 특징값이 번호를 따라 흘러가면 그 특징은 '실패 원인'이 아니라 "
            "'수집 순서'를 잡고 있을 수 있다. 점선은 24/25번 경계다."),
    "04_": ("ROC 곡선 (팀 고정 5-fold)",
            "왼쪽 위로 붙을수록 좋은 모델이다. 대각선(점선)은 무작위 수준이다. 범례의 AUC는 곡선 아래 넓이다."),
    "05_": ("반복 교차검증 AUC 분포",
            "분할을 20번 바꿔 얻은 AUC 20개를 점으로 찍었다. 세로 막대 = 중앙값, 가로선 = 5~95% 범위. 가로선이 길수록 분할 운에 따라 "
            "결과가 많이 흔들린다는 뜻이다. 회색 = 기준선, 초록 = 특징 하나만, 파랑 = 본 모델."),
}

GLOSSARY = [
    ("AUC", "성공 1개와 실패 1개를 무작위로 골랐을 때 모델이 성공 쪽에 더 높은 점수를 줄 확률. 0.5 = 동전 던지기, 1.0 = 완벽. 임계값과 무관하게 '구분 능력'을 본다."),
    ("교차검증(k-fold)", "Development를 k묶음으로 나눠, k−1묶음으로 학습하고 남은 1묶음으로 평가하기를 k번 반복. 모든 에피소드가 한 번씩 '처음 보는 데이터'로 예측된다."),
    ("OOF 예측", "Out-of-fold. 교차검증에서 그 에피소드를 학습에 쓰지 않은 모델이 낸 예측. 정직한 성능 계산에 쓴다."),
    ("반복 CV AUC", "나누는 방식을 20번 바꿔 교차검증을 반복하고, 매번 40개 OOF 예측으로 AUC를 계산한 것. 중앙값 = 대표값, [5%, 95%] = 분할 운에 따른 흔들림 범위."),
    ("고정 5-fold", "염승민 저장소의 data/splits/fold_1~5. 팀원 결과와 같은 조건으로 비교하기 위한 분할."),
    ("앞→뒤 / 뒤→앞", "Development를 에피소드 번호 순으로 앞 20개·뒤 20개로 나눠 한쪽으로 학습하고 다른 쪽을 평가. 수집 순서가 바뀌어도 통하는지 점검."),
    ("기준선", "비교용 최소 성능. '전부 성공이라고 찍기'와 '에피소드 번호만 쓰기'(진단용, 실제 입력 금지). 번호 기준선보다 낮으면 순서 정보보다도 약하다는 뜻."),
    ("균형정확도", "성공 재현율과 실패 재현율의 평균. 클래스 수가 달라도 공정하게 비교된다."),
    ("실패 재현율", "실제 실패 중 모델이 실패라고 맞힌 비율."),
    ("pre / post 태그", "pre = 놓기 전(원인이 될 수 있는 값), post = 놓은 뒤(결과). 품질 점수에는 pre만 쓴다."),
    ("중첩 격자탐색", "SVM의 C·gamma를 바깥 학습 데이터 안에서만 다시 4-fold로 나눠 고르는 방식. 평가 데이터가 선택에 새지 않게 한다."),
]


def build(run_dir, out_path=None):
    run_dir = Path(run_dir).resolve()
    from training.runner import read_run_record
    rec = read_run_record(run_dir)            # <실험이름>__run.json 우선, 없으면 experiment_config.json
    if rec.get("scheme") == "repeated_nested_cv":
        from reporting.nested_report import build_nested
        return build_nested(run_dir, rec, out_path)
    cfg = rec["input_config"]
    reg_font, bold_font, font_note = register_fonts()
    SAFE_MODE["on"] = font_note.startswith("CID")
    S = styles(reg_font, bold_font)
    summary = pd.read_csv(run_dir / "summary.csv", encoding="utf-8-sig")
    diffs = pd.read_csv(run_dir / "repeated_cv_auc_differences.csv", encoding="utf-8-sig")
    diag = pd.read_csv(run_dir / "features" / "feature_diagnostics.csv", encoding="utf-8-sig")
    refs_p = run_dir / "features" / "reference_checks.csv"
    refs = pd.read_csv(refs_p, encoding="utf-8-sig") if refs_p.exists() and refs_p.stat().st_size > 5 else pd.DataFrame()
    interp = parse_interpretation(run_dir / "interpretation.md")
    W = A4[0] - 36 * mm
    models = [m["key"] for m in cfg["models"]]
    feats = rec["what_was_analyzed"]["features"]
    data = rec["data"]
    F = []

    # ---- 표지·요약
    F += [P(f"실험 보고서 · {escape(cfg['experiment_name'].split('__')[0])}", S["title"]),
          P(md_inline(cfg["experiment_name"]), S["sub"]),
          P(f"실행 {rec['run_id']} · 보고서 생성 {datetime.now():%Y-%m-%d %H:%M} · 설정 파일 {escape(rec['config_file'])}", S["sub"]),
          Spacer(1, 6)]
    F.append(P("1. 한눈에 보기", S["h1"]))
    if "한눈에 보기" in interp:
        F += lines_to_flow(interp["한눈에 보기"], S)
    else:
        F.append(P("해석 미작성(run 폴더에 interpretation.md를 작성한 뒤 다시 생성).", S["body"]))
    best = summary[summary.kind == "model"].sort_values("rep_auc_median", ascending=False).iloc[0]
    ep_row = summary[summary.entry.str.startswith("baseline__episode_number")]
    box = (f"<b>핵심 숫자</b> · 본 모델 중 최고 반복CV AUC: <b>{escape(best.entry)} {best.rep_auc_median:.3f}</b> "
           f"[{best.rep_auc_p05:.3f}, {best.rep_auc_p95:.3f}]")
    if len(ep_row):
        box += f" · 에피소드 번호 기준선: {ep_row.iloc[0].rep_auc_median:.3f} · 무작위 수준: 0.500"
    F.append(P(box, S["box"]))

    # ---- 무엇을 했나
    F.append(P("2. 무엇을 했나", S["h1"]))
    F.append(P("2.1 목적", S["h2"]))
    F.append(P(md_inline(cfg["description"]), S["body"]))
    F.append(P("2.2 데이터와 분할", S["h2"]))
    dc, tc = data["development_counts"], data["test_counts"]
    test_eps = pd.read_csv(run_dir / models[0] / "test_predictions.csv", encoding="utf-8-sig")
    t_list = ", ".join(f"{'실패' if r.label == 0 else '성공'} {int(r.ep_no):02d}" for _, r in test_eps.sort_values(["label", "ep_no"]).iterrows())
    F.append(table([["구분", "개수", "용도"],
                    ["Development", f"{data['development']}개 (실패 {dc['fail']} / 성공 {dc['success']})",
                     "학습과 교차검증. 모델 선택은 여기서만 한다."],
                    ["Test", f"{data['test']}개 (실패 {tc['fail']} / 성공 {tc['success']})",
                     f"마지막에 1번만 평가하는 참고값(1개 틀리면 12.5%p). 포함: {t_list}"],
                    ["제외", f"{len(data['skipped'])}개", "이벤트 미검출·파일 오류 시 제외(사유 기록)"]],
                   S, [0.16 * W, 0.24 * W, 0.60 * W]))
    F.append(P(md_inline(f"분할 출처: {cfg['split'].get('source', cfg['split'].get('dir'))}"), S["cap"]))

    F.append(P("2.3 사용한 특징", S["h2"]))
    rows = [["특징 이름", "쉬운 설명", "계산식", "태그·단위"]]
    for n, d in feats.items():
        rows.append([n, d.get("plain", "-"), d["definition"], f"{d['tag']} · {d['unit']}"])
    F.append(table(rows, S, [0.22 * W, 0.36 * W, 0.30 * W, 0.12 * W]))
    F.append(P("두 특징 모두 에피소드 하나만으로 계산되고 학습되는 값이 없어 미리 계산해도 정보 누수가 없다. "
                       "스케일링은 모델 안(교차검증 fold 안)에서 한다. 에피소드 번호·시간·길이는 모델 입력에 넣지 않았다.", S["cap"]))
    fig_dir = run_dir / "figures"
    ex = sorted(fig_dir.glob("00_*.png"))
    if ex:
        F.append(KeepTogether([image(ex[0], W), P(f"<b>그림 0. {FIGURE_GUIDE['00_'][0]}</b> — {FIGURE_GUIDE['00_'][1]}", S["cap"])]))

    F.append(P("2.4 모델", S["h2"]))
    rows = [["모델(key)", "종류", "설정", "하이퍼파라미터 선택"]]
    for m in cfg["models"]:
        p = ", ".join(f"{k}={v}" for k, v in m.get("parameters", {}).items())
        g = ("격자 " + ", ".join(f"{k}∈{v}" for k, v in m["grid"].items()) + f" / 안쪽 {m.get('inner_cv', 4)}-fold") if m.get("grid") else "고정(탐색 없음)"
        rows.append([m["key"], m["name"], p, g])
    F.append(table(rows, S, [0.24 * W, 0.17 * W, 0.30 * W, 0.29 * W]))
    for m in cfg["models"]:
        hp = run_dir / m["key"] / "chosen_hyperparameters_by_fold.csv"
        mc = json.loads((run_dir / m["key"] / "model_config.json").read_text(encoding="utf-8"))
        if hp.exists():
            h = pd.read_csv(hp, encoding="utf-8-sig")
            txt = " · ".join(f"fold{int(r.fold)}: " + ", ".join(f"{c}={r[c]}" for c in h.columns if c != "fold") for _, r in h.iterrows())
            F.append(P(md_inline(f"`{m['key']}` 팀 고정 5-fold에서 고른 값: {txt}. "
                                         f"최종 모델(Development 40개 전체): {mc.get('final_model_chosen_params')}"), S["cap"]))

    F.append(P("2.5 평가 방법", S["h2"]))
    cv = cfg["cv"]
    for s in [
        f"<b>주 지표 — 반복 교차검증 AUC</b>: Development {data['development']}개를 층화 {cv['n_splits']}-fold로 나눠 평가하는 것을 "
        f"분할을 바꿔 {cv['n_repeats']}번 반복했다(seed {cv['seed']}). 반복마다 AUC 1개 → 중앙값과 5~95% 범위로 보고.",
        "<b>팀 비교용 — 고정 5-fold</b>: 염승민 저장소와 같은 fold 파일로 평가.",
        "<b>순서 편향 점검 — 앞→뒤, 뒤→앞</b>: 에피소드 번호 순 앞 20개로 학습 → 뒤 20개 평가, 그 반대.",
        "<b>비교 대상</b>: 특징 하나만 쓴 로지스틱, '전부 성공' 기준선, 에피소드 번호 기준선(진단용).",
        "<b>Test</b>: Development 전체로 다시 학습해 Test를 1번만 평가. 결과를 보고 모델·특징·임계값을 바꾸지 않는다.",
        "<b>임계값</b>: 로지스틱 확률 0.5, SVM 결정값 0으로 고정.",
    ]:
        F.append(P(s, S["bullet"], bulletText="•"))

    # ---- 결과
    F.append(PageBreak())
    F.append(P("3. 결과", S["h1"]))
    F.append(P("3.1 성능 비교", S["h2"]))
    rows = [["항목", "반복CV AUC\n중앙값 [5%, 95%]", "반복CV\n균형정확도", "고정 5-fold\n정확도", "실패\n재현율", "앞→뒤\nAUC", "뒤→앞\nAUC", "Test\n맞힌 수"]]
    for _, r in summary.iterrows():
        nt = int(round(r.test_accuracy * data["test"])) if pd.notna(r.test_accuracy) else "-"
        rows.append([nice_name(r.entry), f"{r.rep_auc_median:.3f} [{r.rep_auc_p05:.3f}, {r.rep_auc_p95:.3f}]",
                     f3(r.rep_balacc_median), f3(r.oof_accuracy), f3(r.oof_failure_recall),
                     f3(r.half_front_to_back_auc), f3(r.half_back_to_front_auc), f"{nt}/{data['test']}"])
    F.append(table(rows, S, [0.27 * W, 0.17 * W, 0.09 * W, 0.10 * W, 0.08 * W, 0.09 * W, 0.09 * W, 0.11 * W]))
    F.append(P("반복CV는 Development 40개 기준. 실패 재현율·정확도는 고정 5-fold OOF 기준. Test는 8개라 참고값.", S["cap"]))

    F.append(P("3.2 모델끼리 차이가 있는가", S["h2"]))
    rows = [["A", "B", "A−B 중앙값", "5%~95%", "판정"]]
    for _, r in diffs.iterrows():
        rows.append([nice_name(r.A), nice_name(r.B), f3(r["median"], True), f"{f3(r.p05, True)} ~ {f3(r.p95, True)}", r.verdict])
    F.append(table(rows, S, [0.24 * W, 0.28 * W, 0.12 * W, 0.17 * W, 0.19 * W]))
    F.append(P("같은 20개 분할에서 반복마다 AUC 차이를 구했다. 범위가 0을 포함하면 '어느 쪽이 낫다고 말할 수 없음'이고, "
                       "이때는 더 단순한 모델을 고른다.", S["cap"]))

    F.append(P("3.3 특징 진단", S["h2"]))
    rows = [["특징", "성공 중앙값", "실패 중앙값", "AUC\nP(성공>실패)", "MWU p", "번호 상관\n(dev / 48)", "번호 편향\n검토 필요"]]
    for _, r in diag.iterrows():
        rows.append([r.feature, f"{r.median_success:.4f}", f"{r.median_fail:.4f}", f3(r.auc_raw_P_success_gt_fail),
                     f"{r.mwu_p_dev:.4f}", f"{r.spearman_ep_no_dev:+.2f} / {r.spearman_ep_no_all48:+.2f}",
                     "예" if r.review_needed else "아니오"])
    F.append(table(rows, S, [0.27 * W, 0.11 * W, 0.11 * W, 0.12 * W, 0.09 * W, 0.16 * W, 0.14 * W]))
    F.append(P("AUC P(성공>실패)가 0.5보다 작으면 성공이 더 작은 값을 가진다는 뜻(방향만 반대, 0.5에서 멀수록 구분력이 큼). "
                       "번호 상관 |ρ| ≥ 0.5면 수집 순서를 대신할 가능성이 있어 '검토 필요'로 표시한다.", S["cap"]))
    if len(refs):
        F.append(P("3.4 이전 계산·팀원 계산과 대조", S["h2"]))
        for _, r in refs.iterrows():
            extra = (f"최대 차이 {float(r.get('max_abs_diff')):.1e}" if r.kind == "equal"
                     else f"Spearman {float(r.get('spearman')):+.2f}, 부호 일치 {float(r.get('sign_agreement')):.2f}")
            F.append(P(md_inline(f"`{r.feature}` vs `{r.reference_file}` ({r.reference_column}) → {r.result}, {extra}"),
                               S["bullet"], bulletText="•"))

    F.append(P("3.5 에피소드별 결과", S["h2"]))
    rows = [["Test 에피소드", "실제"] + [m for m in models]]
    preds = {m: pd.read_csv(run_dir / m / "test_predictions.csv", encoding="utf-8-sig").set_index("episode_id") for m in models}
    for _, r in test_eps.sort_values(["label", "ep_no"]).iterrows():
        rows.append([f"{int(r.ep_no):02d}", "성공" if r.label else "실패"] +
                    [("맞음" if preds[m].loc[r.episode_id, "correct"] else "틀림") for m in models])
    F.append(table(rows, S, [0.18 * W, 0.12 * W] + [0.70 * W / len(models)] * len(models)))
    er = pd.read_csv(run_dir / models[0] / "repeated_cv_episode_error_rate.csv", encoding="utf-8-sig")
    hard = er[er.error_rate >= 0.5].sort_values(["label", "ep_no"])
    if len(hard):
        txt = ", ".join(f"{'실패' if r.label == 0 else '성공'} {int(r.ep_no):02d}({r.error_rate:.0%})" for _, r in hard.iterrows())
        F.append(P(md_inline(f"`{models[0]}`가 반복CV 20번 중 절반 이상 틀린 Development 에피소드: {txt}. "
                                     "영상 확인 후보이자, 현재 특징으로 설명되지 않는 사례다."), S["body"]))

    # ---- 그림
    F.append(PageBreak())
    F.append(P("4. 시각화와 읽는 법", S["h1"]))
    k = 1
    for p in sorted(fig_dir.glob("*.png")):
        if p.name.startswith("00_"):
            continue
        title, guide = FIGURE_GUIDE.get(p.name[:3], (p.stem, ""))
        if p.name.startswith("01_"):
            title += f" — {p.stem.split('__')[-1]}"
        w = W if not p.name.startswith("04_") else 0.62 * W
        F.append(KeepTogether([image(p, w), P(f"<b>그림 {k}. {escape(title)}</b> — {guide}", S["cap"])]))
        k += 1

    # ---- 해석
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
    F.append(table([["용어", "뜻"]] + [list(g) for g in GLOSSARY], S, [0.2 * W, 0.8 * W]))

    F.append(P("8. 재현과 파일 위치", S["h1"]))
    rel = str(run_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
    for s in [f"다시 실행: `python src/run_experiment.py {rec['config_file']}` (저장소 루트에서, 새 run 폴더가 생김)",
              f"결과 폴더: `{rel}/` — comparison.md, experiment_config.json(무엇을 어떻게 했는지 전체 기록), summary.csv, 모델별 폴더, figures/",
              f"이 보고서 다시 만들기: `python src/make_report.py {rel}`",
              f"실행 환경: Python {rec['environment']['python']}, scikit-learn {rec['environment']['scikit_learn']} · 실행 시간 {rec['elapsed_seconds']}초 · 글꼴 {font_note}"]:
        F.append(P(md_inline(s), S["bullet"], bulletText="•"))

    REPORT_DIR.mkdir(exist_ok=True)
    out_path = Path(out_path) if out_path else REPORT_DIR / f"{cfg['experiment_name']}__{rec['run_id']}.pdf"

    def footer(c, d):
        c.saveState()
        c.setFont(reg_font, 7.5)
        c.setFillColor(MUTED)
        c.drawString(18 * mm, 10 * mm, safe(f"{cfg['experiment_name']} · {rec['run_id']}"))
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}")
        c.restoreState()

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title=cfg["experiment_name"], author="CLAUDE pipeline")
    doc.build(F, onFirstPage=footer, onLaterPages=footer)
    return out_path
