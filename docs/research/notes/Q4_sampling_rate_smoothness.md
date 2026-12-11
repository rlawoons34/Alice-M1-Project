# Q4. 샘플링률이 다른 시계열(30 Hz vs 9.3 Hz)에서 미분 기반 운동학 특징(속도·가속도·jerk·매끄러움)을 공정하게 비교하는 법

작성: 2026-12-11. 범위: 30 Hz(real, 48개 에피소드)와 9.3 Hz(sim, 43개 에피소드) 관절 궤적에서 특징을 뽑는 방법. 신뢰도 라벨: 높음 / 중간 / 낮음.
접근 제한: PMC(pmc.ncbi.nlm.nih.gov), Springer, HAL, Europe PMC는 이번 세션에서 봇 확인·403·타임아웃으로 막혀 본문을 읽지 못했다. 그래서 Balasubramanian 2012/2015와 Hogan & Sternad 2009의 **본문 수식·수치는 직접 확인하지 못했다**. SPARC/LDLJ 정의는 1저자(Balasubramanian)가 공개한 참조 코드와 2020 Frontiers 논문 본문(접근됨)으로 교차 확인했다. 확인한 출처와 못 한 출처는 각 항목에 표시했다.

### 핵심 문헌 요약표

| # | 문헌 | 서지 확인 | 용도 | 비용 | 신뢰도 |
|---|---|---|---|---|---|
| 1 | Balasubramanian, Melendez-Calderon, Burdet (2012) "A Robust and Sensitive Metric for Quantifying Movement Smoothness", IEEE TBME 59(8):2126–2136 | 저자·제목·권호·쪽 확인. DOI 10.1109/TBME.2011.2179545는 기억에 의존했고 검색으로 확인하지 못함(미확인) | SPARC의 원형(SAL) | 낮음 | 중간(초록 수준만) |
| 2 | Balasubramanian, Melendez-Calderon, Roby-Brami, Burdet (2015) "On the analysis of movement smoothness", J NeuroEng Rehabil 12 | 저자·제목·저널·연도 확인. DOI 10.1186/s12984-015-0090-9(URL에서 확인). 논문 번호(12:112로 기억)는 미확인 | SPARC(적응형 차단주파수) 정의, LDLJ와의 비교 | 낮음 | 중간(본문 미접근, 코드로 교차 확인) |
| 3 | Hogan & Sternad (2009) "Sensitivity of Smoothness Measures to Movement Duration, Amplitude, and Arrests", J Motor Behavior 41(6):529–534 | 저자·제목·권·쪽·DOI 10.3200/35-09-004-RC 확인(MIT DSpace). 호수(6)는 미확인 | 무차원 jerk(LDLJ)의 근거 | 낮음 | 높음(서지), 중간(수식) |
| 4 | Melendez-Calderon, Shirota, Balasubramanian (2021, Vol.8 2020) "Estimating Movement Smoothness From Inertial Measurement Units", Front. Bioeng. Biotechnol. | DOI 10.3389/fbioe.2020.558771 확인 | SPARC/LDLJ는 "속도"에만 유효, 차단주파수 6 Hz 상한 사례 | 낮음 | 높음 |
| 5 | Singh, Bible, Liu, Zhang, Singapogu (2021) "Motion Smoothness Metrics for Cannulation Skill Assessment: What Factors Matter?", Front. Robot. AI 8:625003 | DOI 10.3389/frobt.2021.625003 확인 | Savitzky-Golay 미분 창 길이가 SPARC/LDLJ 값에 주는 영향 | 낮음 | 높음 |
| 보조 | Gulde & Hermsdörfer (2018) "Smoothness Metrics in Complex Movement Tasks", Front. Neurol. 9:615, DOI 10.3389/fneur.2018.00615 | 확인 | LDJ·SAL의 시행 길이 의존성 | 낮음 | 높음 |
| 보조 | Rubanova, Chen, Duvenaud (2019) "Latent ODEs for Irregularly-Sampled Time Series", NeurIPS 32 (arXiv:1907.03907) | 확인 | 불규칙 샘플 학습의 무거운 대안(이 프로젝트에는 비권장) | 높음 | 높음(서지) |

---

## 1. SPARC와 LDLJ의 정의, 그리고 샘플링률·잡음·길이·진폭에 대한 강건성. 약 9 Hz에서 쓸 수 있는 것은?

### Takeaway
SPARC와 LDLJ는 둘 다 **속도(speed) 프로파일**에서 계산해야 유효하다. SPARC는 기본 최대 차단주파수가 10 Hz여서, 9.3 Hz 데이터(나이퀴스트 4.65 Hz)에서는 그대로 쓸 수 없다. 두 도메인 모두에 **같은 고정 차단주파수(예: 3–4 Hz)** 를 강제해야 비교할 수 있다. LDLJ는 시행 길이에 강하게 의존하므로 **창 길이를 초 단위로 고정**해야 한다. 짧은 1 s 창(10 Hz 격자에서 10샘플)에서는 두 지표 모두 신뢰하기 어렵다. 매끄러움 지표는 이송(transport)·하강 구간처럼 더 긴 구간에만 쓰는 것이 안전하다(추론).

### Cited Findings
- **[2012 TBME]** spectral arc length를 다른 매끄러움 지표들과 비교했다. 데이터는 뇌졸중 환자, 건강한 피험자, 시뮬레이션 움직임이다. 결론은 SAL이 타당하고 일관되며, 운동 행동 변화에 반응하고, 측정 잡음에 강건하다는 것이다(PubMed 초록 요약을 검색 결과로 봄. 본문 수치는 미확인). 서지: IEEE TBME 59(8):2126–2136. — [PubMed 22180502](https://www.pubmed.gov/22180502/)
- **[2015 JNER]** 임의의 움직임에 대한 매끄러움 분석 틀을 제안했다. 매끄러움은 "운동의 연속성/비간헐성"으로 정의되며, **진폭과 지속시간에 독립적**이어야 한다고 한다. 원래 SAL이 시간 스케일링에 민감했던 점을 고치려고 수정판(SPARC)을 제시했다. — [Imperial Spiral 레코드](https://spiral.imperial.ac.uk/entities/publication/4bff20ac-ffa9-45f1-b232-2938ba73d1b7), [JNER DOI](https://link.springer.com/10.1186/s12984-015-0090-9)
- **[참조 구현, 1저자 GitHub]** 함수 시그니처는 `sparc(movement, fs, padlevel=4, fc=10.0, amp_th=0.05)`다. 입력은 "movement speed profile"이다. 영(0) 패딩 길이는 `nfft = 2**(ceil(log2(N)) + padlevel)`다. 크기 스펙트럼은 최댓값으로 정규화한다. 차단주파수는 `fc`(최대 10 Hz)와, 정규화 스펙트럼이 `amp_th = 0.05` 아래로 떨어지는 주파수 중에서 정해진다. 이 정의는 SPARC가 아니라 dimensionless jerk에 대한 것이다: `dimensionless_jerk(movement, fs)`는 `-(D**3 / v_peak**2) * sum(jerk**2) * dt`로 계산한다. 여기서 D = len/fs(초), v_peak = max|speed|, jerk = `np.diff(speed, 2)/dt**2`(속도의 2차 차분, 즉 위치의 3차 미분)다. `log_dimensionless_jerk = -log|DJ|`다. — [siva82kb/SPARC smoothness.py](https://raw.githubusercontent.com/siva82kb/SPARC/master/scripts/smoothness.py)
- **[2020/21 Frontiers]** SPARC와 LDLJ-V는 **속도에 적용할 때만 유효**하며, 가속도에 직접 적용하는 것은 틀리다. 이 논문은 측정 잡음을 의도적으로 분석에서 뺐고, 잡음 효과는 2012·2015 논문을 참조하라고 했다. 모션캡처 데이터는 0위상 2차 Butterworth로 20 Hz 저역통과했다. LDLJ-V용 신호는 6 Hz로 저역통과했다. SPARC의 적응형 차단주파수는 "≤ 6 Hz"(ω_c ≤ 12π)로 제한했다. 이산(discrete) 움직임에만 적용되고 리듬 운동에는 적용되지 않는다고 한계를 밝혔다. 검증 데이터는 시뮬레이션과 뇌졸중 환자 4명(250회 움직임)이다. — [Frontiers 10.3389/fbioe.2020.558771](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2020.558771/full)
- **[Hogan & Sternad 2009]** jerk 기반 매끄러움 연구들의 결과가 서로 엇갈리는 이유 하나로, 연구마다 스케일링 인자가 달라 진폭·지속시간에 다르게 반응한다는 점을 들었다. 차원이 있는(dimensional) jerk 척도는 실제 매끄러움과 **반대 방향으로** 변할 수 있다. 무차원(dimensionless) jerk 척도는 매끄럽고 협응된 움직임에서 벗어나는 흔한 경우를 더 잘 포착한다(초록). — [MIT DSpace 1721.1/67327](https://dspace.mit.edu/handle/1721.1/67327)
- **[Gulde & Hermsdörfer 2018]** 120 Hz 모션캡처로 차 끓이기 과제를 측정했다(젊은 성인 8명, 노인 8명). 미분 후 0.1 s(12프레임) loess로 평활했다. LDJ(β = −0.85)와 SAL(β = −0.86)은 **시행 지속시간에 강하게 의존**했다(p < 0.01). 저자들은 LDJ·SAL을 쓸 때 시행 길이를 통제하라고 권한다. 집단 판별 효과크기 Cohen's d는 LDJ 4.19, NoP 2.53, SAL 1.95, SM 1.69였다. 샘플링률 효과는 분석하지 않았다. — [Front. Neurol. 9:615](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2018.00615/full)
- **[후속 비교 연구, 검색 스니펫 수준]** 아급성기 뇌졸중 환자 연구에서 SPARC와 LDLJ만 우수한 신뢰도(ICC > 0.9)와 낮은 측정오차(CV < 10%)를 보였다. 시간영역 지표들은 지속시간과 잡음 민감성 때문에 제한적이었다. — [PMC11134951](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11134951/) (본문 미확인, 스니펫 기반, 신뢰도 중간)
- 2020/21 Frontiers 논문은 2015 논문이 제안한 일부 확장(다른 신호에의 적용)이 수학적 논증이나 실험적 검증으로 뒷받침되지 않았다고 지적했다. — [Frontiers 2020](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2020.558771/full)

### Inferences
- **9.3 Hz에서의 SPARC (신뢰도 중간–높음).** 기본 `fc = 10 Hz`는 9.3 Hz 데이터의 나이퀴스트(4.65 Hz)보다 높다. 그래서 sim은 스펙트럼 끝(나이퀴스트)까지, real(나이퀴스트 15 Hz)은 10 Hz까지 적분하게 된다. 적분 구간이 달라져 두 도메인의 값이 체계적으로 갈린다. 해결책은 두 도메인 모두 `fc`를 **같은 값(예: 3.0 Hz 또는 4.0 Hz, 4.65 Hz 미만)** 으로 고정하는 것이다. Frontiers 2020도 차단주파수 상한을 6 Hz로 낮춰 쓴 사례다. 로봇 pick-and-place의 손 속도 성분은 대부분 저주파일 가능성이 높아서 3–4 Hz 상한이 정보 손실을 크게 일으키지는 않을 것으로 본다. 다만 데이터로 확인해야 한다(PSD를 그려 볼 것).
- **LDLJ의 길이·진폭 의존성.** 참조 구현은 D³/v_peak²로 정규화한다. 따라서 창 길이 D를 **초 단위로 고정**하면 D³ 항은 상수가 된다. 반면 Gulde 2018이 보고한 지속시간 의존성(β ≈ −0.85)은 남은 의존성이 크다는 뜻이다. 에피소드 전체나 길이가 가변인 구간을 쓰면 길이 자체가 교란변수가 된다. 길이가 가변인 구간에서는 "구간 길이"를 별도 특징으로 넣고, LDLJ를 길이에 대해 잔차화(residualize)하는 방안을 고려할 수 있다.
- **놓기 직전·직후 1 s 창 (신뢰도 높음).** 10 Hz 격자에서 1 s는 10샘플이고, 위치에서 jerk까지 3차 차분하면 7샘플만 남는다. 이렇게 짧으면 SPARC의 스펙트럼 해상도도 의미가 없다(영 패딩은 보간일 뿐 해상도를 늘리지 않는다). 또 놓기 순간에는 손 속도가 0 근처라서 v_peak 정규화가 불안정해진다. 결론적으로 1 s 창에서는 SPARC/LDLJ를 쓰지 말고, **평균 속도, 속도 최댓값, 끝점 속도, RMS 가속도** 같은 저차 통계만 쓰는 편이 안전하다. SPARC/LDLJ는 "이송 시작부터 놓기까지의 하강 구간"처럼 최소 2–3 s 이상인 구간에만 적용한다.
- **어느 쪽이 9 Hz에서 더 쓸 만한가 (신뢰도 중간).** SPARC는 미분이 필요 없다(속도까지만 필요). 그래서 저샘플링·잡음 환경에서 LDLJ보다 덜 취약할 것으로 추정한다. LDLJ는 속도에서 2번 더 미분하므로 잡음 증폭이 크다. 둘 다 "속도" 입력이어야 하므로, palm 위치에서 속도를 구하는 1차 미분의 품질이 핵심이다.

### Gaps
- 2012 TBME, 2015 JNER 본문의 정확한 수식, 기본값(본문에 쓰인 ω_c^max, V̄), 잡음 실험 수치(SNR 등)는 접근 차단으로 직접 확인하지 못했다. 코드 기본값 `fc = 10 Hz`, `amp_th = 0.05`는 1저자의 구현이라 논문과 일치할 가능성이 높지만 확인되지 않았다.
- SPARC/LDLJ의 **샘플링률 자체에 대한 민감도**를 체계적으로 다룬 논문은 찾지 못했다. 이번 검색 범위의 연구(Gulde 120 Hz, Singh 100 Hz, Frontiers 2020)는 모두 단일 샘플링률을 썼다.
- Hogan & Sternad 2009 본문의 정확한 정규화 형태(D⁵/A² 진폭 정규화인지, D³/v_peak² 피크속도 정규화인지)와 arrests(정지)에 대한 수치 결과는 본문 PDF가 405로 막혀 미확인이다.

---

## 2. 샘플링률과 미분이 속도·가속도·jerk 추정에 주는 영향 (필터링, Savitzky-Golay, 스플라인, 다운샘플링 vs 업샘플링)

### Takeaway
고차 미분일수록 잡음이 증폭되고, 평활(smoothing) 파라미터가 매끄러움 지표의 **절대값을 바꾼다**(Singh 2021). 따라서 두 도메인에 **물리 단위(초·Hz)로 동일한 필터**를 적용해야 한다. 30 Hz 신호를 9.3 Hz 수준의 대역으로 **낮추는(anti-alias 후 리샘플)** 방향은 공정하다. 9.3 Hz를 30 Hz로 업샘플링해도 정보는 생기지 않는다(추론).

### Cited Findings
- **[Singh et al. 2021]** 100 Hz 센서 데이터에서 3차 Savitzky-Golay로 도함수를 추정했다(유한차분보다 낫다는 이유로 선택). 창 길이 5, 25, 51, 101, 201 샘플(약 0.05, 0.25, 0.51, 1, 2 s)을 비교했다. **LDLJ와 SPARC의 평균값은 창 길이에 따라 유의하게 달라졌다.** 최소 평활(창 5)은 GRS와의 연관성이 유의하게 낮았고, 창 5에서 25로 갈 때 상관이 가장 크게 개선되었다. 그 이후로는 안정성이 비슷했다. 저자 권고는 "합리적인 양의 평활을 적용하라"이다. 샘플링률 비교는 하지 않았다. 그림 1은 평균 0.06 mm 크기의 잡음 피크가 고차 미분에서 증폭되는 예를 보여 준다. — [Front. Robot. AI 8:625003](https://pmc.ncbi.nlm.nih.gov/articles/PMC8085519/)
- **[Frontiers 2020]** 위치 데이터는 0위상 2차 Butterworth 20 Hz로, LDLJ-V 입력은 6 Hz로 저역통과했다. — [Frontiers 2020](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2020.558771/full)
- **[Winter의 잔차분석, 2차 출처]** 차단주파수 범위에서 필터 전후 잔차를 비교하고, 잔차 곡선이 평탄해지는 지점을 최적 차단주파수로 고른다(Winter 교재 2판 41–43쪽으로 인용됨). 양방향(dual-pass) 2차 Butterworth에서는 차단주파수 보정계수 C = 0.802를 쓴다. Duarte & Watanabe는 이 방법이 운동학 데이터를 과평활하는 경향이 있다고 경고했다. 한 검증 연구는 잔차분석 차단주파수가 실제 최적값과 상관이 없고, 특히 샘플링률이 높을 때 유의하게 낮게 나온다고 보고했다. — [Duarte & Watanabe, ResidualAnalysis 노트북](https://nbviewer.jupyter.org/github/BMClab/BMC/blob/master/notebooks/ResidualAnalysis.ipynb), [biomch-l 포럼](https://biomch-l.isbweb.org/forum/biomch-l-forums/biomch-l-1988-2010/2718-optimal-cutoff-frequency-for-data-smoothing) (2차 출처, 신뢰도 중간)
- **[Pezzack, Norman & Winter 1977]** 미분 기법 비교의 고전으로, Butterworth 필터 후 미분한 결과가 가속도계 실측과 잘 맞았다고 한 후속 연구가 인용한다. — 검색 결과 스니펫에서만 확인([uni-konstanz CPA](https://ojs.ub.uni-konstanz.de/cpa/article/view/3627/3410)). 원문 서지(J Biomech 10권, 1977)는 기억에 의존하며 미확인이다(신뢰도 중간).
- **[수치미분 일반]** SG 필터의 도함수는 창마다 다항식 적합이 바뀌어 들쭉날쭉할 수 있다. 3차 도함수(jerk)에 벌점을 주는 정규화 방법은 매끄러운 추정을 만든다. 선형 필터는 잡음 억제와 신호 왜곡 사이의 트레이드오프를 피할 수 없다. — [van Breugel et al., arXiv:2009.01911](https://arxiv.org/pdf/2009.01911) (arXiv, 검색 스니펫 수준, 신뢰도 중간)

### Inferences (프로젝트 적용 레시피, 신뢰도 중간)
1. **공통 격자.** 두 도메인을 모두 10 Hz 격자로 맞추되 순서를 지킨다. real(30 Hz)은 먼저 **anti-alias 저역통과(0위상 Butterworth 2차, fc = 3 Hz)** 를 하고 나서 10 Hz로 리샘플한다. sim(9.3 Hz)은 **같은 fc = 3 Hz 필터**를 원래 9.3 Hz에서 적용한 뒤 10 Hz로 선형 또는 cubic 보간한다. 이렇게 하면 두 도메인의 유효 대역폭이 같아진다. 9.3 Hz를 10 Hz로 올리는 것은 거의 1:1이라 보간 인공물이 작다.
   - fc 근거: 나이퀴스트 4.65 Hz의 약 65%다. Frontiers 2020이 LDLJ에 6 Hz를 썼는데, 우리는 나이퀴스트 제약 때문에 그보다 낮춰야 한다. 최종값은 real 데이터 PSD 또는 Winter식 잔차분석으로 2–4 Hz 범위에서 고른다. 단 잔차분석은 과평활 경향이 있다(위 인용).
   - 정규화 차단주파수: `butter(2, fc/(fs/2))`. sim은 3/4.65 ≈ 0.645, real은 3/15 = 0.2다. 짧은 에피소드에서는 `filtfilt`의 padlen이 신호보다 길어질 수 있으니 확인한다.
2. **미분은 공통 격자 위에서, 같은 방법으로.** 10 Hz 격자에서 SG 미분을 쓰고(`savgol_filter(x, window_length=7, polyorder=3, deriv=k, delta=0.1)`, 창 0.7 s), 창은 **초 단위로 고정**한다. Singh 2021에서 너무 짧은 창(0.05 s)은 불안정했고 0.25 s 이상부터 안정되었다. 10 Hz에서 0.5–0.7 s(5–7샘플)는 그 범위 안에 든다. jerk(3차)는 polyorder ≥ 3이 필요하므로 창은 최소 5샘플이어야 한다.
3. **FK 순서.** sim 관절각에 잡음이 있으면 FK의 비선형성이 잡음을 손바닥 위치로 전파한다. 필터는 **관절각에 먼저** 적용하고 FK를 하는 것을 기본으로 하고, palm 궤적에 한 번 더 같은 필터를 거는 것과 비교한다. 이것은 추론이며 문헌 근거는 없다.
4. **업샘플링 금지 원칙.** 9.3 Hz를 30 Hz로 올리면 cubic 보간이 만든 곡선의 매끄러움이 그대로 jerk 값에 들어간다. 그러면 sim이 인위적으로 매끄러워 보인다. 반대로 30 Hz 쪽에는 고주파 잡음이 남는다. 결과적으로 **jerk 크기만으로도 도메인 판별이 가능해진다**(도메인 누출). 저역통과 후 다운샘플링은 이 누출을 줄인다.
5. **도메인 누출 점검.** 특징 추출 뒤 "real vs sim" 분류기를 따로 학습한다. jerk·SPARC 계열 특징만으로 도메인 판별 정확도가 높게 나오면, 그 특징은 성공/실패가 아니라 도메인을 학습하고 있을 위험이 있다.

### Gaps
- "저샘플 신호에 맞춰 고샘플 신호를 낮춰야 하나, 아니면 그 반대인가"를 직접 실험한 운동학 논문은 찾지 못했다. 위 권고는 신호처리 원리(나이퀴스트, 대역 일치)에서 나온 추론이다.
- Winter 교재(Biomechanics and Motor Control of Human Movement)의 원문 권고(예: 보행 표지점의 일반적인 차단주파수)는 직접 확인하지 못했다.
- 스플라인 미분(예: Woltring GCVSPL)과 SG를 저샘플(약 10 Hz) 조건에서 비교한 연구는 찾지 못했다.

---

## 3. 시간 정규화 (고정 점 수 vs 고정 초, 무차원 지표, 이벤트 정렬 창, DTW)

### Takeaway
이 프로젝트에서는 **놓기 이벤트에 정렬한 고정 초(seconds) 창**이 기본이다. 고정 점 수(예: 101점) 정규화는 속도·가속도의 물리 단위를 왜곡하므로 미분 특징에 쓰면 안 된다(추론). 매끄러움 지표는 무차원이라도 실증적으로 길이에 의존한다(Gulde 2018).

### Cited Findings
- 매끄러움은 진폭과 지속시간에 독립적이어야 하며, 원래 SAL의 시간 스케일링 민감성을 수정한 것이 SPARC다. — [2015 JNER 레코드](https://spiral.imperial.ac.uk/entities/publication/4bff20ac-ffa9-45f1-b232-2938ba73d1b7)
- 차원이 있는 jerk 척도는 길이·진폭 때문에 반직관적으로 변하며, 무차원화가 필요하다. — [Hogan & Sternad 2009, MIT DSpace](https://dspace.mit.edu/handle/1721.1/67327)
- 그런데도 LDJ와 SAL은 시행 길이에 강하게 의존했다(β ≈ −0.85, −0.86). — [Gulde & Hermsdörfer 2018](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2018.00615/full)

### Inferences (신뢰도 중간)
- **창 정의(초 단위, 10 Hz 격자).**
  - `pre_release = [t_r − 1.0, t_r)`: 10샘플.
  - `post_release = [t_r, t_r + 1.0]`: 10–11샘플.
  - `transport`: 파지 완료부터 t_r까지 가변 길이다. 구간 길이를 별도 특징으로 둔다.
  - 이벤트 시각 t_r은 손가락 열림 속도가 임계값을 넘는 시점처럼 정의할 수 있다. **필터를 거친 10 Hz 신호**에서 검출해야 두 도메인의 검출 지연이 같아진다. t_r의 시간 해상도는 ±0.05 s(격자 반 칸)이며, sim은 원래 샘플 간격이 0.108 s라 실제 불확실성이 더 크다.
- **단위 정규화.** 속도는 m/s로 둔다. 비율 특징이 필요하면 "놓기 시 속도 / 이송 구간 피크 속도"처럼 **같은 에피소드 안에서 만든 무차원 비율**을 쓴다. 이렇게 하면 도메인 간 스케일 차이(sim 동역학 차이)도 일부 상쇄된다.
- **고정 점 수 정규화(0–100%)** 는 시간축을 늘이거나 줄이므로 m/s, m/s³ 값을 바꾼다. 형태 비교나 DTW 템플릿 용도로만 쓴다.
- **DTW.** 두 도메인을 같은 10 Hz 격자로 리샘플한 뒤에만 적용해야 한다. 샘플 수가 3배 다르면 warping path 길이와 누적 거리가 달라져 거리 스케일이 도메인에 따라 바뀐다. 에피소드가 각 수십 개라 DTW-kNN은 가능하지만, 해석 가능한 특징 기반 접근보다 우선순위가 낮다.

### Gaps
- 서로 다른 샘플링률에서 DTW를 쓸 때의 편향을 직접 다룬 논문은 이번 조사에서 확보하지 못했다.
- 이벤트 정렬 창 길이(1 s)가 적절한지에 대한 문헌 근거도 없다. 데이터에서 0.5/1.0/1.5 s로 민감도를 확인해야 한다.

---

## 4. 다중 샘플링률·불규칙 샘플 시계열을 가볍게 분류하는 방법

### Takeaway
불규칙 샘플 전용 딥러닝(Latent ODE, GRU-D 등)은 무겁다. 에피소드 91개 규모에서는 **공통 격자 리샘플링과 물리 단위 특징, 그리고 트리/선형 모델**이 현실적인 기준선이다(추론).

### Cited Findings
- Rubanova, Chen, Duvenaud (2019)는 ODE-RNN(연속시간 은닉 동역학)으로 Latent ODE의 인식 네트워크를 대체했다. 불규칙 샘플 데이터에서 RNN 기반 대응 모델보다 성능이 우수하다고 주장한다. NeurIPS 2019, arXiv:1907.03907. — [NeurIPS 초록](https://papers.nips.cc/paper/2019/hash/42a6845a557bef704ad8ac9cb4461d43-Abstract.html), [arXiv](https://arxiv.org/abs/1907.03907v1)
- GRU-D(Che et al. 2018)는 이산시간 RNN을 연속시간 관측으로 확장해 관측값이나 은닉 상태에 지수 감쇠를 적용한다고 서베이가 설명한다. 1차 출처는 이번에 확인하지 못했다. — [서베이 arXiv:2012.00168](https://arxiv.org/pdf/2012.00168) (arXiv, 저자는 Shukla & Marlin으로 기억하지만 미확인)

### Inferences
- 우리 데이터는 "불규칙"이 아니라 **도메인마다 일정한 서로 다른 샘플링률**이다. 그래서 불규칙 샘플 모델이 필요 없고, 저역통과 + 공통 격자로 충분하다(신뢰도 높음).
- 테스트 데이터에 도메인 라벨이 없다. 하지만 샘플링률(타임스탬프 간격)로 도메인을 사실상 식별할 수 있다. 원 샘플링률을 특징에 넣으면 분류기가 도메인 지름길을 학습할 수 있으므로 넣지 않는다. 대신 위 1~3절의 "대역 일치" 처리로 도메인 흔적을 줄인다(신뢰도 중간).

### Gaps
- "리샘플링을 기준선으로 쓴 경량 다중 샘플링률 분류"를 운동학·로봇 데이터에서 직접 비교한 논문은 찾지 못했다.

---

## 종합: 문헌별 적용 레시피·비용·위험 (추론 위주, 근거 문헌 표시)

| 특징 | 계산 레시피 (두 도메인 동일) | 근거 | 비용 | 9.3 Hz / 짧은 창 위험 |
|---|---|---|---|---|
| 놓기 시 손 속도 | 관절각 → Butterworth 2차 0위상 fc = 3 Hz → 10 Hz 리샘플 → FK → SG(창 0.7 s, 3차, deriv = 1) → t_r ± 0.1 s 평균 \|v\| | Singh 2021, Frontiers 2020 | 낮음 | t_r 검출 오차(±0.1 s)가 큼. 속도는 1차 미분이라 비교적 안정 |
| 1 s 전 구간 평균/최대 속도, RMS 가속도 | 위 신호에서 [t_r − 1, t_r) 통계 | 위와 동일 | 낮음 | 10샘플이라 가속도 RMS는 잡음에 민감하다. 경계에서 SG가 왜곡되므로 창 밖까지 포함해 미분한 뒤 잘라낸다 |
| 피크 jerk | SG deriv = 3(창 ≥ 0.7 s). 단일 최대값 대신 95백분위수 사용 | Hogan & Sternad 2009(차원 jerk의 반직관성), Singh 2021 | 낮음 | **높음.** 10 Hz에서 3차 미분은 잡음 지배적이고, sim 잡음 때문에 도메인 누출 가능. 보조 특징으로만 쓰고 도메인 판별 점검 필수 |
| 하강 구간 매끄러움 (SPARC) | 하강 구간(≥ 2 s 권장) speed 프로파일 → `sparc(v, fs=10, padlevel=4, fc=3.0, amp_th=0.05)` | 2015 JNER, 참조 코드, Frontiers 2020 | 낮음(코드 공개) | `fc` 기본값 10 Hz를 그대로 쓰면 도메인 편향. 구간이 짧으면 스펙트럼 해상도 부족 |
| 하강 구간 매끄러움 (LDLJ) | 같은 speed에 고정 길이 창 → `log_dimensionless_jerk(v, fs=10)` | Hogan & Sternad 2009, 참조 코드 | 낮음 | 길이 의존성(Gulde 2018). v_peak가 작으면 불안정. SPARC보다 잡음에 취약 |
| 손가락 열림 속도 | 손가락 각 → 같은 필터 → SG deriv = 1 → 놓기 ±0.5 s의 최대 열림 각속도 | 원리 기반(문헌 직접 근거 없음) | 낮음 | sim 손가락이 명령을 추종하지 못하면 열림 속도가 도메인마다 체계적으로 다를 수 있음 |

전체 구현 비용: **낮음(반나절)**. scipy의 `butter`/`filtfilt`/`savgol_filter`와 SPARC 참조 코드 몇십 줄이면 된다. 민감도 분석(fc 2/3/4 Hz, SG 창 0.5/0.7/0.9 s, 이벤트 창 0.5/1.0/1.5 s)까지 포함하면 **중간(1–2일)**.
