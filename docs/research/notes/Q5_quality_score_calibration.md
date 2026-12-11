# Q5. 0–100 품질 점수 설계 · 확률 보정 · 점수 일관성 검증 (관절 궤적 기반 놓기 판정)

조사일: 2026-12-11. 도구 호출 약 17회. 원문(PDF 본문)을 직접 확인한 것은 Niculescu-Mizil & Caruana 2005, Liao et al. 2020(arXiv v2), Fard et al. 2016(WCECS)이고, 나머지는 초록·색인 페이지·2차 요약 수준이다. 각 항목에 확인 수준을 표시했다.
FARPLS(로봇 궤적 선호 라벨링)는 이미 정리되어 있으므로 다시 요약하지 않는다. 전문가 순위 라벨을 만들 때 참고 링크로만 쓴다.

표기: [논문] = 논문/출처가 직접 말한 것, [추론] = 우리 프로젝트에 맞춘 해석. 신뢰도 = 높음/중간/낮음.

---

## 질문 1. 운동학(kinematics) 기반 숙련도·동작 품질 점수: 수십 개 샘플 로봇 환경에 옮겨 쓸 수 있는 점수 구조는?

### Takeaway
수술 숙련도 평가(JIGSAWS 계열)는 "해석 가능한 전역 운동 특징 몇 개(시간, 경로 길이, 속도, 부드러움, 곡률) + 로지스틱 회귀 같은 단순 분류기 + 사람 단위 교차검증" 구조이고, 점수는 전문가 점수(GRS)와의 Spearman 상관으로 검증한다. 재활 운동 평가(Liao 2020)는 "올바른 기준 동작의 분포에서 얼마나 벗어났는가"를 0–1로 사상하는 scoring function을 명시적으로 정의한다. 우리 (b)안(성공 에피소드 기준 대비 동작 품질)과 구조가 가장 비슷하다.

### 논문 카드

#### P1. JIGSAWS 데이터셋 (Gao et al. 2014) — 검증 기준 데이터, 신뢰도 중간
- 서지: Gao Y., Vedula S.S., Reiley C.E., Ahmidi N., Varadarajan B., Lin H.C., Tao L., Zappella L., …, Hager G.D. (2014). "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS): A Surgical Activity Dataset for Human Motion Modeling." M2CAI – MICCAI Workshop. DOI: 미확인(워크숍 논문, DOI 없음으로 보임) — [JHU CIRL 페이지](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/), [bibbase](https://bibbase.org/network/publication/gao-vedula-reiley-ahmidi-varadarajan-lin-tao-zappella-etal-jhuisigestureandskillassessmentworkingsetjigsawsasurgicalactivitydatasetforhumanmotionmodeling-2014). 저자 목록 중간("…")은 미확인.
- 규모 [논문/2차]: 피험자 8명. 2차 리뷰 기준 봉합 39회, 매듭 36회, 바늘 통과 20회, 합계 95회 — [Gesture Recognition in Robotic Surgery: a Review (arXiv 2102.00027)](https://arxiv.org/pdf/2102.00027). 숙련도 라벨은 modified OSATS 기반 GRS(Global Rating Score)이고, 2015년 3월 배포판에 전체 GRS가 추가되었다 — [JHU CIRL](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/).
- 우리에게 주는 의미 [추론]: 과제당 시행이 20–39회로 우리 도메인당 N≈45와 같은 규모다. 이 규모에서도 "운동학만으로 점수 회귀 + 순위 상관 검증"이 표준 프로토콜로 받아들여진다는 근거로 쓸 수 있다. JIGSAWS가 정한 LOSO/LOUO(시행 단위 제외 / 사람 단위 제외) 교차검증은 우리 "도메인(real/sim) 단위 제외"와 비슷한 일반화 검증이다.

#### P2. Fard et al. — 해석 가능한 운동 지표 6종 + LR, 신뢰도 높음(2016 학회판 원문 확인) / 중간(2018 저널판)
- 서지:
  - 학회판(원문 확인): Fard M.J., Ameri S., Chinnam R.B., Pandya A.K., Klein M.D., Ellis R.D. (2016). "Machine Learning Approach for Skill Evaluation in Robotic-Assisted Surgery." Proc. World Congress on Engineering and Computer Science (WCECS) 2016, Vol I. arXiv:1611.05136 — [arXiv PDF](https://arxiv.org/pdf/1611.05136)
  - 저널판(서지만 확인, 본문 수치 미확인): Fard M.J., Ameri S., Ellis R.D., Chinnam R.B., Pandya A.K., Klein M.D. (2018). "Automated robot-assisted surgical skill evaluation: Predictive analytics approach." Int J Med Robot Comput Assist Surg 14(1). DOI 10.1002/rcs.1850 — [DeepBlue](https://deepblue.lib.umich.edu/handle/2027.42/141457?show=full)
- 문제/데이터 [논문]: da Vinci 봉합 과제, 전문가 대 초보자 분류. GRS를 기준으로 두 그룹으로 나눴다(JIGSAWS 봉합 데이터).
- 핵심 아이디어 [논문]: 6개 운동 지표(완료 시간, 경로 길이, 깊이 지각, 속도, 부드러움(jerk), 곡률)에서 평균·표준편차로 17개 특징을 만들고, PCA를 거쳐 로지스틱 회귀와 SVM으로 분류한다. 부드러움은 "jerk 최소화"로, 곡률은 κ = |v×a|/|v|³로 정의한다 — [arXiv 1611.05136](https://arxiv.org/pdf/1611.05136)
- 논문 수치 [논문]: 표 I 기준 전체 정확도는 LR LOSO 85.7%, LR LOUO 70.5%, SVM LOSO 58.7%, SVM LOUO 72.1%. 다만 본문은 "LOUO 71.9%"라고 써서 표와 어긋난다(원문 내부 불일치) — [arXiv 1611.05136](https://arxiv.org/pdf/1611.05136)
- 프로젝트 대응 [추론]: 우리 "놓기 이전(원인) 특징 ≤5개" 규칙과 거의 같은 설계다(지표 수가 적고 물리적으로 해석 가능하며 LR을 씀). 시행 단위 제외(85.7%)와 사람 단위 제외(70.5%)의 격차는 "보지 못한 조건으로 일반화하면 성능이 크게 떨어진다"는 사례이므로, real↔sim 교차 도메인 평가에서 비슷한 하락을 예상하고 보고하는 근거로 쓴다.
- 비용: 낮음(반나절). 이미 특징을 뽑았다면 지표 정의를 맞추기만 하면 된다.
- N≈45 위험: 17개 특징 + PCA는 우리 규모에서 과적합 위험이 있다. 우리 규칙(≤5개)이 더 보수적이다. 그리고 그들의 성능 수치는 피험자 8명 규모에서 나온 것이므로 일반화된 기대치로 쓰면 안 된다.

#### P3. Zia & Essa 2018 — 운동학 기반 숙련 점수 회귀 + Spearman 검증, 신뢰도 중간(초록 수준)
- 서지: Zia A., Essa I. (2018). "Automated surgical skill assessment in RMIS training." Int J Comput Assist Radiol Surg 13:731–739. DOI 10.1007/s11548-018-1735-5. IPCAI 2018 채택. arXiv:1712.08604 — [arXiv](https://arxiv.org/abs/1712.08604), [Crossref](https://api.crossref.org/works/10.1007%2FS11548-018-1735-5)
- 핵심 아이디어 [논문]: 로봇 운동학만 사용한다. 전역(holistic) 특징 4종(Sequential Motion Texture, DFT, DCT, Approximate Entropy)과 가중 특징 융합으로 숙련도 분류와 "정확한 점수 예측"을 한다. HMM 기반 기존 방법보다 분류 성능이 좋다고 보고한다 — [arXiv abstract](https://arxiv.org/abs/1712.08604)
- 논문 수치 [논문]: 점수 예측은 평균 Spearman 상관이 최대 0.61이다 — [arXiv abstract](https://arxiv.org/abs/1712.08604). 회귀기 종류와 데이터 분할 세부는 확인하지 못했다(Gaps).
- 프로젝트 대응 [추론]: 점수의 타당성을 "정확도"가 아니라 "기준 점수와의 순위 상관(Spearman)"으로 보고하는 관례의 직접 근거가 된다. 우리에게는 GRS 같은 전문가 점수가 없다. 그래서 (i) 팀원 2–3명이 영상이나 궤적 플롯을 보고 일부 에피소드(예: 성공 15개)를 순위 매기고 Spearman/Kendall을 보고하거나, (ii) FARPLS 방식의 쌍대 선호 라벨을 만들어 쓰는 방식으로 대체할 수 있다.
- 비용: 특징 재현은 높음(>2일, SMT·ApEn 구현). 검증 방식(Spearman)만 빌리면 낮음.
- N≈45 위험: 주파수·엔트로피 특징은 고차원이어서 우리 규모와 "≤5개 특징" 규칙에 맞지 않는다. 검증 프로토콜만 옮기는 것을 권한다.

#### P4. Liao, Vakanski, Xian 2020 — 기준 동작 대비 편차를 0–1로 사상하는 scoring function, 신뢰도 높음(arXiv 원문 확인)
- 서지: Liao Y., Vakanski A., Xian M. (2020). "A Deep Learning Framework for Assessing Physical Rehabilitation Exercises." IEEE Trans Neural Syst Rehabil Eng 28(2). DOI 10.1109/TNSRE.2020.2966249. arXiv:1901.10435 — [arXiv](https://arxiv.org/abs/1901.10435), [X-MOL 색인](https://www.x-mol.com/paper/1235643006598234112)
- 데이터 [논문]: UI-PRMD. 건강한 피험자 10명이 10개 재활 운동을 각 10회 수행했다. Vicon으로 측정한 117차원 관절 각도 시계열이다. 올바른 수행과 (근골격 제약 환자를 흉내 낸) 잘못된 수행을 모두 녹화했다 — [arXiv PDF v2](https://arxiv.org/pdf/1901.10435v2.pdf)
- 핵심 아이디어 [논문]: (1) 성능 지표(performance metric)로 오토인코더 저차원 표현 위 GMM 로그우도와 거리 기반 지표를 쓴다. (2) scoring function으로 지표값을 [0,1] 동작 품질 점수로 사상한다. (3) 그 점수를 정답으로 신경망을 학습한다. scoring function은 기준(올바른) 동작 지표의 평균 μ와 표준편차 δ로 정규화한 로지스틱 형태다. 예: 식 (10)은 대략 x̄ = (1 + exp(x/(μ+3δ) − α₁))⁻¹ 꼴로, 기준 동작이 (μ±3δ) 안에 있으면 점수가 1에 가깝다. 식 (12)는 1 − |y − μ|이고, 0 이하이면 상수 α₅다. 식 (10)·(11)은 단조 감소하며 "지표 분포를 보존하도록" 설계했다고 밝힌다 — [arXiv PDF v2](https://arxiv.org/pdf/1901.10435v2.pdf)
- 논문의 점수 표시 근거 [논문]: "88%" 같은 점수가 환자에게 직관적이고 진척을 스스로 확인하게 해 준다는 것을 0–1 점수화의 이유로 든다 — [arXiv PDF v2](https://arxiv.org/pdf/1901.10435v2.pdf)
- 프로젝트 대응 [추론]: (b) 동작 품질 중심 점수의 구체 공식으로 바로 옮길 수 있다.
  - 외측 CV 학습 폴드의 **성공 에피소드만**으로 각 원인 특징 f_j의 기준 μ_j^S, σ_j^S를 구한다(누수 방지).
  - 하위 점수: q_j = 1 / (1 + exp(|f_j − μ_j^S| / σ_j^S − α)), α≈2–3(기준의 ±2–3σ 안이면 q≈1에 가까움). "방향이 있는" 특징(예: 놓기 높이는 낮을수록 좋음)은 절댓값 대신 한쪽 편차 max(0, f_j − μ_j^S)를 쓴다.
  - 종합: Q = Σ_j w_j q_j, Σw_j = 1. w_j는 동일 가중치, 또는 학습 폴드 표준화 LR 계수의 |β_j| 비율.
  - 점수 = 100·Q.
- 비용: 낮음~중간(반나절~1일). 신경망 부분은 쓰지 않고 scoring function만 차용한다.
- N≈45 위험: 성공 기준 분포를 폴드당 성공 ~20개(real), ~13개(sim)로 추정하게 되어 σ 추정이 불안정하다. 중앙값/MAD 같은 강건 추정을 권한다[추론]. α 같은 자유 매개변수를 데이터로 튜닝하면 과적합되므로 사전에 고정하고(예: α=2) 근거를 적는다.

### Cited Findings (요약)
- JIGSAWS는 피험자 8명, 과제별 20–39회 시행, GRS(modified OSATS) 라벨을 가진 소규모 운동학 데이터셋이다 — [JHU CIRL](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/); [arXiv 2102.00027](https://arxiv.org/pdf/2102.00027)
- 6개 운동 지표 + LR로 전문가/초보자를 분류했고, LOSO 85.7%, LOUO 70.5%(본문은 71.9%로 표기, 불일치)다 — [arXiv 1611.05136](https://arxiv.org/pdf/1611.05136)
- 운동학 전역 특징 융합 점수 예측은 평균 Spearman 최대 0.61이다 — [arXiv 1712.08604](https://arxiv.org/abs/1712.08604)
- 재활 동작 품질은 기준 동작 통계(μ, δ)로 정규화한 단조 감소 로지스틱 scoring function으로 [0,1]에 사상한다. 데이터는 10명×10운동×10회다 — [arXiv 1901.10435v2](https://arxiv.org/pdf/1901.10435v2.pdf)

### Inferences
- 옮겨 쓸 수 있는 구조는 "≤5개 해석 가능 특징 → (a) LR 확률, (b) 기준 대비 편차 하위 점수의 가중합"이다. 딥러닝 부분(Liao의 NN, Zia의 고차원 특징)은 옮기지 않는다.
- 문헌의 "점수 검증"은 전부 외부 기준 점수(GRS, 정답 품질 점수)가 있어야 성립한다. 우리에게는 성공/실패 이진 라벨뿐이다. 그래서 (1) 라벨과의 단조성(AUC), (2) 소규모 수작업 순위 또는 쌍대 선호(FARPLS 방식)와의 Spearman/Kendall, 두 층으로 검증해야 한다.

### Gaps
- Zia & Essa의 회귀기 종류, 점수 대상(GRS 총점인지 하위 항목인지), 분할 방식은 확인하지 못했다(초록만 확인).
- Fard 2018 저널판의 수치는 확인하지 못했다(학회판만 원문 확인).
- Liao 2020 표 IV(운동별 평균 절대 편차) 수치와 올바른/잘못된 동작의 분리도 수치는 추출하지 못했다.

---

## 질문 2. 로봇 과제 성능·품질 지표: 부드러움, 효율, 성공 가능성

### Takeaway
"부드러움"은 지표 선택이 결과를 바꾼다. Balasubramanian et al. 2015는 평균제곱 jerk가 부드러움의 타당한 척도가 아니라고 밝혔다. 같은 그룹의 후속 연구는 동작 크기·지속시간과 무관한 SPARC 또는 LDLJ(무차원 로그 jerk, 속도 신호 기준)를 권한다. 학습된 성공 감지기를 보상으로 쓰는 로봇 학습 문헌은 이번 조사에서 원문 수준으로 확인하지 못했다(Gaps).

### P5. Balasubramanian, Melendez-Calderon, Roby-Brami, Burdet 2015 — 부드러움 지표 분석, 신뢰도 중간(초록·2차 요약)
- 서지: Balasubramanian S., Melendez-Calderon A., Roby-Brami A., Burdet E. (2015). "On the analysis of movement smoothness." J NeuroEng Rehabil 12:112. DOI: 미확인(10.1186/s12984-015-0090-9로 기억하지만 검증하지 못함) — [PMC4674971](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674971), [HAL](https://hal.sorbonne-universite.fr/hal-01271058/document)
- 핵심 [논문/검색 요약]: 부드러움을 "동작의 연속성·비간헐성"으로 정의하고 진폭·지속시간과 독립적이어야 한다고 본다. 평균제곱 jerk는 타당한 부드러움 척도가 아니라고 지적한다. 후속 연구(Frontiers Bioeng Biotechnol, 10.3389/fbioe.2020.558771, 저자 미확인)는 흔히 쓰는 지표 중 SPARC와 LDLJ-V만 그 성질을 만족하며, 둘 다 **속도 신호**에 쓸 때만 타당하다고 경고한다 — [Frontiers PDF](https://www.frontiersin.org/articles/10.3389/fbioe.2020.558771/pdf)
- 프로젝트 대응 [추론]: (b)안의 "부드러움" 하위 점수는 관절각 jerk의 RMS 대신 **놓기 직전 구간 관절 속도(또는 손끝 속도 노름)의 LDLJ 또는 SPARC**를 쓴다. 그래야 에피소드 길이와 이동 거리 차이(real 텀블러 대 sim 큐브)에 덜 흔들린다.
- 비용: 낮음(반나절). LDLJ는 한 줄 수식이고 SPARC는 공개 구현이 있다(구현 위치는 미확인).
- N≈45 위험: 샘플링 주기와 필터링에 민감하다. real과 sim의 샘플링 주기가 다르면 리샘플링 후 계산해야 한다[추론].

### Cited Findings
- 평균제곱 jerk는 타당한 부드러움 척도가 아니고, 부드러움은 진폭·지속시간과 독립적인 성질이어야 한다 — [PMC4674971](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674971)
- SPARC와 LDLJ-V만 그 성질을 만족하고, 속도 신호에 쓸 때만 타당하다 — [Frontiers 10.3389/fbioe.2020.558771](https://www.frontiersin.org/articles/10.3389/fbioe.2020.558771/pdf)
- 수술 숙련 평가는 효율 지표(완료 시간, 경로 길이, 깊이 이동량)와 부드러움·곡률을 함께 쓴다 — [arXiv 1611.05136](https://arxiv.org/pdf/1611.05136)

### Inferences
- 우리 "원인 특징" 후보와의 대응: 놓기 높이/속도 → 성공 가능성 직접 원인, 손가락 동기화 → 파지 해제 품질, 부드러움(LDLJ) → 일반 동작 품질. 효율(경로 길이, 시간)은 성공과 인과 연결이 약할 수 있으므로 품질 점수에서 빼거나 가중치를 낮추는 쪽이 설계 근거를 설명하기 쉽다.

### Gaps
- 학습된 성공 감지기를 보상·품질 점수로 쓰는 로봇 학습 논문(예: 비전 기반 success detector)은 도구 호출 한도 때문에 원문을 확인하지 못했다. 이 영역은 다른 조사자나 추가 조사가 필요하다.
- 로봇 pick-and-place에서 "궤적 품질 점수"를 0–100으로 정의한 동료 심사 논문은 찾지 못했다.

---

## 질문 3. 소표본 확률 보정: Platt, isotonic, Brier, 신뢰도 도표, ECE, 교차검증 보정

### Takeaway
Niculescu-Mizil & Caruana 2005가 가장 직접적인 근거다. (1) 로지스틱 회귀는 원래 보정이 잘 되어 있다. (2) 보정 집합이 작으면(약 200–1000개 미만) 보정이 오히려 성능을 해친다. (3) 작은 집합에서는 isotonic보다 Platt이 낫다. 우리 N≈45(외측 테스트 폴드 ~9개)에서는 **별도 사후 보정을 하지 않고**, L2 정규화 LR의 OOF 확률을 그대로 쓰는 쪽이 근거가 있다. 보정 평가는 Brier와 calibration intercept/slope("weak calibration")까지만 보고하는 것이 소표본 권고와 맞는다(Van Calster et al. 2019).

### P6. Niculescu-Mizil & Caruana 2005 — 신뢰도 높음(원문 PDF 확인)
- 서지: Niculescu-Mizil A., Caruana R. (2005). "Predicting good probabilities with supervised learning." Proc. ICML 2005, pp. 625–632. DOI 10.1145/1102351.1102430 — [mlanthology](https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting), [원문 PDF](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- 데이터 규모 [논문]: 이진 분류 8개 문제(ADULT, COV_TYPE, LETTER.P1/P2, MEDIS, MG, SLAC, HS). 각 모델은 4000개로 학습하고 독립된 1000개로 보정한다. 학습 곡선 분석에서는 보정 집합 크기를 32개부터 8192개까지 2배씩 바꾸고, 문제당 10회 시행한다 — [원문 PDF](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- 논문이 말한 것 [논문, 원문 문장 기반]:
  - Platt scaling은 왜곡이 시그모이드 모양일 때 가장 효과적이다. isotonic은 임의의 단조 왜곡을 고칠 수 있지만 그만큼 과적합되기 쉬워서, 데이터가 적으면 Platt보다 나쁘다.
  - "보정 집합이 작을 때(약 200–1000개 미만) Platt scaling이 9개 학습법 모두에서 isotonic보다 낫다." 1000개 이상이면 isotonic이 Platt과 같거나 낫다.
  - 신경망, bagged tree, **로지스틱 회귀**처럼 원래 보정이 잘 된 방법은 보정 집합이 아주 커도 개선이 거의 없다. 보정 집합이 작으면 "보정이 실제로 성능을 해친다."
  - Platt 방법에는 과적합 억제 장치가 들어 있다. 목표값을 0/1 대신 y+ = (N+ + 1)/(N+ + 2), y− = 1/(N− + 2)로 쓴다.
  - 보정기를 모델 학습 집합으로 학습하면 편향이 생기므로 독립 검증 집합을 써야 한다.
  - 평가는 제곱 오차(=Brier), log-loss, 신뢰도 도표(reliability diagram)로 한다.
- 프로젝트 대응 [추론]:
  - 보정 단계: L2-LR(또는 shrinkage LDA)의 출력을 **사후 보정 없이** 그대로 확률로 쓴다. 정규화 강도 C만 내측 CV에서 log-loss 기준으로 고른다. 근거는 "LR은 원래 보정이 잘 되어 있고, 작은 보정 집합은 해롭다"는 논문의 직접 진술이다.
  - shrinkage LDA는 사후확률이 가우시안 가정에 의존하므로 보정이 필요할 수 있다. 그때는 isotonic 말고 Platt(1-D 로지스틱)을 쓰고, 반드시 내측 CV의 OOF 점수로 학습한다(sklearn `CalibratedClassifierCV(method="sigmoid", cv=inner)` 방식).
  - 결과는 반복 외측 CV의 OOF 확률을 모아 Brier, log-loss, (빈 5개 정도의) 신뢰도 도표로 보고한다.
- 비용: 낮음(반나절).
- N≈45 위험: 논문의 "작다"는 기준이 200–1000개다. 우리 45개는 그 범위에서도 한참 아래이므로 보정 효과를 증명하려고 하면 안 되고, "보정을 하지 않는 선택"의 근거로만 써야 한다.

### P7. Van Calster et al. 2019 (+ 2016 calibration hierarchy) — 신뢰도 높음(PMC 원문 확인)
- 서지: Van Calster B., McLernon D.J., van Smeden M., Wynants L., Steyerberg E.W. (2019). "Calibration: the Achilles heel of predictive analytics." BMC Med 17:230. DOI 10.1186/s12916-019-1466-7 — [PMC6912996](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)
  - 위계 원전: Van Calster B. et al. (2016). "A calibration hierarchy for risk models was defined: from utopia to empirical data." J Clin Epidemiol 74:167–176. DOI 10.1016/j.jclinepi.2015.12.005 — [PMC6912996 참고문헌](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996), [KU Leuven](https://lirias.kuleuven.be/retrieve/577522)
- 논문이 말한 것 [논문]:
  - 보정 위계는 mean(평균 예측 = 사건율), weak(calibration intercept 목표 0, slope 목표 1), moderate(유연한 보정 곡선), strong(모든 공변량 패턴에서 일치, "유토피아적")이다.
  - slope < 1이면 예측이 너무 극단적이고, 이는 과적합의 징후다.
  - 보정 곡선 평가에는 "사건 200명, 비사건 200명 이상"이 제안되어 왔다. "작은 데이터에서는 weak calibration(intercept, slope)만 평가하는 것이 정당하다."
  - 작은 데이터에서는 Ridge/Lasso 같은 과적합 방지 절차를 고려하라. 다만 "벌점화가 기적의 해법은 아니다"라고 하며, 작은 데이터에서는 모델을 아예 만들지 않는 것도 합리적이라고 말한다.
- 프로젝트 대응 [추론]:
  - 보정 보고: 외측 CV OOF 확률 p̂에 대해 logit(P(y=1)) = a + b·logit(p̂)를 적합해 **calibration slope b와 intercept a**를 보고한다(반복 CV 평균 ± 표준편차). 신뢰도 도표는 "참고용(빈 5개, 빈마다 n 표기)"으로만 넣는다.
  - slope가 1보다 확연히 작으면 정규화를 강화한다(C를 낮춘다).
- 비용: 낮음.
- N≈45 위험: 권고 최소치(200/200) 대비 1/10 이하다. 그래서 intercept/slope의 신뢰구간이 넓게 나오므로 부트스트랩 CI를 함께 보고해야 한다.

### 보조 출처 (카드 생략)
- Guo C., Pleiss G., Sun Y., Weinberger K.Q. (2017). "On Calibration of Modern Neural Networks." ICML 2017. arXiv:1706.04599. 현대 신경망은 보정이 나쁘고, temperature scaling("Platt scaling의 단일 매개변수 변형")이 대부분 데이터셋에서 놀랍도록 효과적이라고 보고한다 — [arXiv](https://arxiv.org/abs/1706.04599). ECE의 정확한 정의는 이번에 열람한 페이지에 없어서 직접 확인하지 못했다.
- Platt J. (1999). "Probabilistic outputs for support vector machines and comparison to regularized likelihood methods." In Advances in Large Margin Classifiers, pp. 61–74 (MIT Press). Zadrozny B., Elkan C. (2002). "Transforming classifier scores into accurate multiclass probability estimates." KDD 2002, pp. 694–699. 두 서지는 Niculescu-Mizil & Caruana 2005의 참고문헌 목록에서 확인했다 — [원문 PDF](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf). Zadrozny & Elkan 2002의 DOI는 미확인이다.

### Cited Findings
- 보정 집합 < 약 200–1000개이면 Platt > isotonic이고, LR처럼 보정이 잘 된 모델은 작은 보정 집합으로 보정하면 오히려 나빠진다 — [Niculescu-Mizil & Caruana 2005](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- Platt 목표값 스무딩: y+ = (N+ + 1)/(N+ + 2), y− = 1/(N− + 2) — [같은 출처](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- 보정기는 모델 학습 집합과 독립된 데이터로 학습해야 한다 — [같은 출처](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- 소표본에서는 weak calibration(intercept, slope)만 평가하는 것이 정당하고, 보정 곡선에는 200/200 이상이 제안된다 — [Van Calster et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)
- temperature scaling은 Platt의 1-매개변수 변형이다 — [Guo et al. 2017](https://arxiv.org/abs/1706.04599)

### Inferences
- 기준선 Brier(항상 기저율을 예측)는 real에서 p₀ = 27/48 = 0.5625 → 0.5625×0.4375 ≈ 0.246, sim에서 p₀ = 17/43 ≈ 0.395 → ≈ 0.239다(직접 계산). Brier Skill Score = 1 − Brier_model/Brier_base를 같이 보고하면 "확률이 기저율보다 얼마나 나은가"를 0–1로 보여줄 수 있다.
- ECE는 빈 수에 민감하고 N≈45에서는 빈당 ~9개라 분산이 크다. 주 지표는 Brier/log-loss/slope로 두고, ECE는 보조로만 쓰는 것이 안전하다.

### Gaps
- ECE 정의 원문(Guo 2017 또는 Naeini et al. 2015)은 이번에 직접 확인하지 못했다.
- 반복 nested CV에서 OOF 확률을 모아 보정을 평가할 때 생기는 반복 간 상관 문제를 다룬 문헌은 찾지 못했다.

---

## 질문 4. "성공확률 점수" 대 "동작 품질 점수"의 장단점, 결합(게이팅) 방법, 점수 일관성 검증

### Takeaway
문헌상 두 점수는 서로 다른 질문에 답한다. (a) 보정 확률 점수는 "이 시행이 성공했을 가능성"이고, 보정 문헌(P6, P7)으로 의미를 정당화할 수 있다. (b) 기준 대비 품질 점수는 "성공한 동작들과 얼마나 닮았나"이고, 재활(P4)·수술 숙련(P2, P3) 문헌의 구조다. 수업 평가 기준이 "점수 설계 근거·일관성·의도대로 동작하는가"이므로 [추론], **(a)를 주 점수로 두고 (b)를 같은 원인 특징으로 만든 설명용 하위 점수로 병기하거나 제한된 범위로 게이팅**하는 하이브리드가 설명 가능성과 검증 가능성이 가장 높다. 검증은 라벨 단조성(AUC = Mann–Whitney), 반복 CV/부트스트랩 점수 안정성, 계수 부호 안정성, (가능하면) 소규모 수작업 순위와의 Spearman/Kendall로 한다.

### 장단점 비교 [추론, 위 인용에 기반]
| 항목 | (a) 100 × 보정 P(성공) | (b) 100 × Σ w_j q_j (성공 기준 대비) |
|---|---|---|
| 의미 | "성공 가능성 %". 보정 지표(Brier, slope)로 검증 가능 | "성공 동작과의 유사도". Liao식 scoring function |
| 라벨과의 관계 | 라벨에 직접 맞춰 학습하므로 AUC가 높게 나오기 쉽다 | 라벨을 직접 쓰지 않으므로(성공 기준 분포만 씀) AUC가 (a)보다 낮을 수 있지만 독립적인 검증이 된다 |
| 성공 내 변별 | 성공 에피소드들이 모두 p̂≈0.9 근처에 몰려 "같은 성공이라도 더 좋은 놓기"를 구별하지 못할 수 있다 | 성공 내 차이(더 낮게·천천히·동기화)를 드러낸다 |
| 소표본 위험 | 확률 극단화(slope<1) → 정규화로 대응 | 기준 μ, σ 추정 불안정, α·가중치 임의성 |
| 설명 근거 | P6, P7 | P4(구조), P2(지표), P5(부드러움 지표 선택) |

### 구체 점수 공식 후보 [추론]
1. **주 점수 (a)**: S_prob = 100 · p̂, p̂ = 외측 CV 테스트 폴드에서 L2-LR(원인 특징 ≤5개, 학습 폴드 표준화)의 예측 확률. 사후 보정은 하지 않는다(P6 근거).
2. **하위 점수 (b)**: S_q = 100 · Σ_j w_j q_j, q_j = 1/(1 + exp(d_j − α)), d_j = 학습 폴드 성공 에피소드 기준의 강건 z(|f_j − median_j^S| / (1.4826·MAD_j^S)), 방향 있는 특징은 한쪽만. α = 2로 사전 고정한다. w_j는 동일 가중치(기본) 또는 |β_j|/Σ|β|.
3. **게이팅 결합(선택)**:
   - 밴드 게이팅: ŷ = 1[p̂ ≥ 0.5]. 성공 예측이면 S = 50 + 50·Q, 실패 예측이면 S = 50·Q. 해석은 "50 이상 = 성공 판정, 그 안의 위치 = 동작 품질"이다. 단점은 p̂≈0.5 근처에서 오분류 하나가 점수를 ±50 점프시킨다는 것이다.
   - 연속 결합(권장): S = 100 · p̂^λ · Q^(1−λ)(기하평균, λ = 0.5~0.7) 또는 S = 100 · (λp̂ + (1−λ)Q). 불연속이 없고, p̂와 Q 각각의 기여를 분해해 보고할 수 있다.
4. **단조성 제약**: 각 원인 특징의 효과 방향을 사전에 명시한다(예: 놓기 높이↑ → 점수↓). LR 계수 부호가 이 사전 방향과 다르면 그 특징을 빼거나 부호를 제약한다(비음수 제약 LR, 또는 특징을 사전 방향으로 뒤집은 뒤 `positive=True` 형태의 제약).

### 점수 일관성 검증 절차 [추론, 근거 표시]
1. **라벨 단조성**: 반복 외측 CV OOF 점수에서 성공 대 실패의 AUC(= Mann–Whitney U / (n₁n₀))와 부트스트랩 95% CI. S_prob, S_q, 결합 점수 각각에 대해 보고한다. "성공 점수 중앙값 > 실패 점수 중앙값"이 기대된다.
2. **보정**: S_prob/100에 대해 Brier, BSS, calibration slope/intercept(P7: 소표본에서는 weak calibration까지만).
3. **반복 안정성(test-retest 대체)**: 반복 nested CV R회(예: 20회)에서 각 에피소드의 OOF 점수 분포를 보고 에피소드별 SD 중앙값과 반복 간 Spearman(점수 순위 일치)을 보고한다. 부트스트랩 재학습 점수의 ICC도 쓸 수 있다.
4. **특징 효과 안정성**: 외측 폴드 × 반복 전체에서 각 계수의 부호 일치율(예: ≥90%)과 사전 방향 일치 여부.
5. **외부 기준과의 순위 상관**(P3 관례): 팀원 2–3명이 성공 에피소드 일부를 블라인드로 순위 매기거나 쌍대 비교(FARPLS 방식)를 하고, S_q 또는 결합 점수와의 Spearman ρ / Kendall τ를 보고한다. 평가자 간 일치도(Kendall's W)도 함께 낸다.
6. **도메인 이동**: real에서 학습하고 sim에서 점수화(또는 반대)했을 때 AUC와 slope가 얼마나 떨어지는지 본다. P2에서 시행 단위 85.7% → 사람 단위 70.5%로 떨어진 것과 같은 하락을 예상한다.
7. **"의도대로 동작" 사례 검증**: 점수 상위·하위 3개 에피소드의 원인 특징값을 표로 제시해, 점수 차이가 사전에 정의한 물리적 이유(높이·속도·동기화)로 설명되는지 보인다.

### Cited Findings
- 품질 점수의 직관적 표시("88%")와 단조 감소 scoring function으로 기준 분포를 보존하는 설계 — [Liao et al. 2020 arXiv v2](https://arxiv.org/pdf/1901.10435v2.pdf)
- 숙련 점수 예측의 검증 지표로 Spearman 상관을 쓴다(최대 0.61) — [Zia & Essa 2018](https://arxiv.org/abs/1712.08604)
- 보정이 잘 된 LR에 작은 보정 집합으로 추가 보정하면 해롭다 — [Niculescu-Mizil & Caruana 2005](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- 소표본에서는 calibration intercept/slope만 평가하는 것이 정당하다 — [Van Calster et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)
- 보지 못한 사람으로 일반화하면(LOUO) 정확도가 LOSO 대비 크게 떨어진다(LR 85.7% → 70.5%) — [Fard et al. 2016](https://arxiv.org/pdf/1611.05136)

### Inferences
- "확률 중심 대 품질 중심"을 양자택일로 고르기보다, **같은 원인 특징 집합에서 두 점수를 모두 만들고** 결합 점수를 주 점수로 두되 기여를 분해해 보여 주는 것이 평가 기준(설계 근거, 일관성, 의도대로 동작)에 가장 잘 맞는다.
- 확률 점수 단독이면 성공 에피소드가 상단에 몰려 "성공 내 품질 차이"를 설명하지 못할 위험이 있다. 이를 Q가 보완한다.
- 가중치·α·λ를 데이터로 튜닝하면 N≈45에서 과적합되고 "설계 근거"도 약해진다. 사전 고정 후 민감도 분석(λ ∈ {0.5, 0.7, 1.0})으로 결론이 바뀌지 않음을 보이는 것이 안전하다.

### Gaps
- 확률 점수와 동작 품질 점수를 게이팅·결합하는 방식을 직접 비교한 동료 심사 논문은 찾지 못했다. 위 결합 공식은 모두 [추론]이다.
- 점수의 test-retest 신뢰도(ICC)를 운동학 기반 자동 점수에 적용해 보고한 1차 출처는 이번 조사에서 확인하지 못했다.
- 로봇 조작 성공 감지기(learned success detector)를 보상·품질 점수로 쓰는 논문은 시간 한도 때문에 검증하지 못했다.

---

### 부록: 논문별 요약표
| # | 논문 | 상태 | 신뢰도 | 우리에게 주는 것 | 비용 | N≈45 위험 |
|---|---|---|---|---|---|---|
| P1 | Gao et al. 2014 JIGSAWS (M2CAI 워크숍) | 동료 심사 워크숍, DOI 미확인 | 중간 | 소표본 운동학 점수 평가 관례, LOSO/LOUO | 낮음 | 해당 없음(참고용) |
| P2 | Fard et al. 2016 WCECS / 2018 IJMRCAS (DOI 10.1002/rcs.1850) | 학회판 원문 확인, 저널판 서지만 | 높음/중간 | 해석 가능한 운동 지표 + LR | 낮음 | 17특징+PCA는 과적합 |
| P3 | Zia & Essa 2018 IJCARS (DOI 10.1007/s11548-018-1735-5; arXiv 1712.08604) | 초록 확인 | 중간 | 점수 검증 = Spearman | 검증만 낮음 / 재현은 높음 | 고차원 특징 부적합 |
| P4 | Liao, Vakanski, Xian 2020 TNSRE (DOI 10.1109/TNSRE.2020.2966249; arXiv 1901.10435) | arXiv 원문 확인 | 높음 | 기준 대비 편차 → [0,1] scoring function | 낮음~중간 | 기준 μ,σ 불안정 |
| P5 | Balasubramanian et al. 2015 JNER 12:112 | 초록·2차 요약, DOI 미확인 | 중간 | 부드러움은 LDLJ/SPARC(속도) | 낮음 | 샘플링 민감 |
| P6 | Niculescu-Mizil & Caruana 2005 ICML (DOI 10.1145/1102351.1102430) | 원문 확인 | 높음 | LR은 사후 보정 불필요, 작은 집합에서는 Platt > isotonic | 낮음 | 보정 효과 입증 불가 |
| P7 | Van Calster et al. 2019 BMC Med (DOI 10.1186/s12916-019-1466-7) | 원문 확인 | 높음 | 소표본에서는 intercept/slope만 | 낮음 | CI 매우 넓음 |
