# Q2·Q3 — 소표본 sim+real 시계열의 도메인 일반화, 좌우(미러) 불변성

작성: 2026-12-11. 웹 검색·원문 페이지 확인 기준. "논문 주장"과 "우리 추론"을 나눠 적었다. 서지에서 직접 확인하지 못한 항목은 "미확인"으로 표시했다. 확신도는 높음/중간/낮음으로 적었다.

핵심 논문 9편 요약(상세는 각 질문 절에 있다):

| # | 논문 | 영역 | 동료심사 | 프로젝트 적합도 | 비용 |
|---|---|---|---|---|---|
| P1 | Gulrajani & Lopez-Paz, In Search of Lost Domain Generalization (ICLR 2021) | A: pooled ERM 대 DG 기법 | 예 | 높음(검증 설계 근거) | 낮음 |
| P2 | Sun, Feng, Saenko, Return of Frustratingly Easy Domain Adaptation, CORAL (AAAI 2016) | A: 2차 통계 정렬 | 예(5년 넘음) | 중간 | 낮음 |
| P3 | Li et al., Adaptive Batch Normalization for practical domain adaptation, AdaBN (Pattern Recognition 2018) | A: 도메인별 정규화 | 예(5년 넘음) | 중간(개념만 참고, 표 특징에서는 도메인별 z-score로 대응) | 낮음 |
| P4 | Chang et al., A Systematic Study of Unsupervised DA for Robust HAR (IMWUT 2020) | A: 센서 시계열 교차 위치 | 예 | 중간 | 개념만 참고 |
| P5 | Lu, Zhu, Wang, HAROOD (KDD 2026 채택, arXiv) | A: HAR OOD 벤치마크 | 채택 표기(arXiv) | 중간 | 개념만 참고 |
| P6 | Mittal, Rudin et al., Symmetry Considerations for Learning Task Symmetric Robot Policies (ICRA 2024) | B: 대칭 증강 | 예 | 중간 | 낮음 |
| P7 | Zhuang et al., MirrorDuo (CoRL 2025, PMLR 305) | B: 양팔/작업공간 미러 시연 쌍 | 예 | 중간 | 개념만 참고 |
| P8 | Wu et al., RoboSTD: Sagittal Mirroring for Bimanual Learning (arXiv 2026) | B: 관절공간 대 작업공간 미러 공식 | 아니오(arXiv) | 높음(미러 부호 규칙 근거) | 낮음 |
| P9 | Ordoñez-Apraez et al., On discrete symmetries of robotics systems (RSS 2023) | B: 형태 대칭 이론·도구 | 예 | 중간 | 중간 |

보조 참고(본문만 확인, 정밀 미검증): Abdolhosseini et al., On Learning Symmetric Locomotion (MIG 2019).

---

## A1. 수십 개 표본에서 도메인을 섞거나 나누는 경량 기법(도메인별 정규화, CORAL, 분기, 가중치, DANN 대안)

### Takeaway
DANN 같은 적대 학습 없이 쓸 수 있는 경량 정렬은 두 가지다. 하나는 CORAL처럼 1·2차 통계를 맞추는 방법이고, 다른 하나는 AdaBN처럼 도메인별 정규화 통계를 따로 두는 방법이다. 표본이 43·48개인 우리 데이터에서는 공분산까지 맞추는 CORAL보다 도메인별 평균·분산 정규화(대각 CORAL 또는 AdaBN의 표 특징 버전)가 현실적이다. 다만 그러려면 테스트 시 도메인을 알아야 하므로 A3의 도메인 판별이 전제 조건이 된다.

### Cited Findings
**P2 — CORAL**
- 서지: Baochen Sun, Jiashi Feng, Kate Saenko. "Return of Frustratingly Easy Domain Adaptation." AAAI 2016(제30회 AAAI, Phoenix), pp. 2058–2065. arXiv:1511.05547. DOI: 미확인(AAAI OJS 기사 10306). 확신도 높음 — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/10306); [researchr BibTeX](https://researchr.org/publication/SunFS16/bibtex)
- 논문 주장: CORrelation ALignment(CORAL)는 source와 target 특징의 2차 통계(공분산)를 맞춰 도메인 차이를 줄인다. target 라벨이 필요 없는 비지도 방법이다 — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/10306)
- 논문 주장(구현): source 특징을 whitening한 뒤 target 공분산으로 다시 coloring한다 — [arXiv 1511.05547](https://ar5iv.arxiv.org/html/1511.05547)
- 문제·데이터 규모: 객체 인식과 감성 분류에 적용했고, bag-of-words 특징과 CNN 특징을 썼다 — [arXiv](https://ar5iv.labs.arxiv.org/html/1511.05547). 이번 조사에서 확인한 수치는 없다.
- 후속: 비선형 변형인 Deep CORAL이 있다 — [ar5iv 1612.01939](https://ar5iv.arxiv.org/html/1612.01939)
- 독립 근거: DomainBed(P1)의 training-domain validation 평균 정확도는 CORAL 67.2, ERM 67.0이다. 차이는 0.2점이다 — [ar5iv 2007.01434](https://ar5iv.labs.arxiv.org/html/2007.01434)

**P3 — AdaBN(도메인별 정규화 통계)**
- 서지: Yanghao Li, Naiyan Wang, Jianping Shi, Xiaodi Hou, Jiaying Liu. "Adaptive Batch Normalization for practical domain adaptation." Pattern Recognition, vol. 80, pp. 109–117, 2018. 초기판은 arXiv:1603.04779("Revisiting Batch Normalization For Practical Domain Adaptation"). DOI: 미확인. 확신도 높음 — [PKU 프로젝트 페이지](https://www.icst.pku.edu.cn/struct/Projects/AdaBN.html); [dblp](https://dblp.uni-trier.de/rec/journals/pr/LiWSHL18.html)
- 논문 주장: 라벨 관련 지식은 각 층의 가중치에, 도메인 관련 지식은 BN 층의 통계에 있다. 그래서 target 도메인의 정규화 통계로 바꾸기만 하면 적응되고, 재학습이나 추가 파라미터는 필요 없다(parameter-free) — [PKU 프로젝트 페이지](https://www.icst.pku.edu.cn/struct/Projects/AdaBN.html)

### Inferences (우리 추론)
- **도메인별 z-score = AdaBN의 표 특징 버전.** 특징 표를 만든 뒤 real과 sim 각각의 평균·표준편차로 표준화하면 AdaBN 아이디어를 딥러닝 없이 그대로 옮길 수 있다. 비용은 낮음(반나절)이다. 주의할 점이 셋 있다.
  1. 통계는 반드시 CV 학습 fold 안에서만 적합한다. 그렇지 않으면 누수가 생긴다.
  2. 테스트 샘플은 도메인 라벨이 없으므로 A3의 판별기(샘플링 간격)로 먼저 도메인을 정하고 해당 도메인의 학습 통계를 적용한다.
  3. **위험:** 우리 도메인은 성공률이 다르다(real 27/21, sim 17/26). 그래서 도메인별 z-score가 클래스 비율 차이까지 지운다. 예를 들어 sim에 실패가 많아 sim 평균이 "실패 쪽"으로 치우치면, 표준화 뒤 sim의 실패 신호가 약해질 수 있다. 대안은 **도메인별 성공 에피소드만으로 기준(평균·분산)을 잡는 "성공 기준 정규화"**다. 이것은 논문 근거가 없는 우리 설계다.
- **CORAL 전체 공분산 정렬은 비권장.** 특징이 20~50개이고 도메인당 표본이 43~48개면 공분산 추정이 불안정하다. 쓰려면 Ledoit-Wolf 수축 공분산이나 대각 성분만 쓴다. 대각만 쓰면 사실상 도메인별 z-score와 같다. 비용은 낮음이다.
- **DANN의 경량 대안:** 표본 91개로는 적대 학습이 불안정하다고 본다(추론). 대신 "도메인 분류기 AUC" 진단이 유용하다. 표준화된 특징만으로 real/sim을 구분하는 로지스틱 회귀의 AUC가 0.5에 가까워지는지를 정렬 정도의 지표로 쓴다. 이 진단은 논문에서 확인한 방법이 아니라 우리 제안이다.
- **분기(gating)·mixture of experts:** 우리 도메인은 샘플링 간격(33 ms 대 약 108 ms)만으로 사실상 결정적으로 구분된다. 따라서 학습된 게이트는 필요 없고, 규칙 기반 분기로 충분하다. "가벼운 분기"라는 교수님 조건에 맞는다.
- **importance weighting:** 도메인 간 성공률 차이를 보정하려면 손실을 (도메인, 클래스) 셀별 역빈도로 가중하는 것이 가장 단순하다. 근거 논문은 이번 조사에서 확보하지 못했다(Gaps 참조).

### Gaps
- 도메인별 BN(Chang et al., CVPR 2019 "Domain-Specific Batch Normalization")은 시간 제약으로 원문을 확인하지 못해 제외했다.
- 소표본(수십 개) 표 데이터에서 CORAL과 도메인별 z-score를 직접 비교한 연구는 찾지 못했다.
- importance weighting(공변량 이동 보정)의 소표본 안정성 연구는 이번 조사 범위에서 확인하지 못했다.

---

## A2. 공통(불변·물리 기반) 모델 대 도메인별 분리 모델 — 실증 비교

### Takeaway
DomainBed(P1)는 신중하게 튜닝한 pooled ERM이 14개 안팎의 DG 기법과 1점 이내로 맞선다는 것을 보였다. HAR 분야(P4, P5)도 "어떤 DG·DA 기법도 일관되게 이기지 못한다"고 보고했다. 따라서 **"공통 특징 + pooled 모델"을 기준선으로 두고, 분리 모델은 같은 nested CV에서 그 기준선을 이길 때만 채택**하는 것이 문헌과 맞는 절차다. 단, 우리처럼 도메인이 2개뿐이면 leave-one-domain-out이 사실상 "한 도메인 학습, 다른 도메인 시험" 한 번이 되므로 해석에 주의해야 한다.

### Cited Findings
**P1 — In Search of Lost Domain Generalization (DomainBed)**
- 서지: Ishaan Gulrajani, David Lopez-Paz. "In Search of Lost Domain Generalization." ICLR 2021. arXiv:2007.01434(v1, 2020-07-02). DOI: 없음/미확인(OpenReview 게재). 확신도 높음 — [arXiv](https://arxiv.org/abs/2007.01434); [ICLR 2021 포스터](https://iclr.cc/virtual/2021/poster/2998)
- 규모: 다중 도메인 데이터셋 7개(Colored MNIST, Rotated MNIST, PACS, VLCS, Office-Home, Terra Incognita, DomainNet)와 모델 선택 기준 3개를 썼다 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434). 알고리즘 수는 판본마다 다르다. arXiv 초록은 9개, ICLR 판 관련 요약은 14개라고 적었다. 인용 시 판본을 명시해야 한다 — [arXiv](https://arxiv.org/abs/2007.01434); [mlanthology](https://mlanthology.org/iclr/2021/gulrajani2021iclr-search)
- 논문 주장: 신중하게 구현한 ERM은 모든 데이터셋에서 최고 수준 성능을 보인다 — [arXiv](https://arxiv.org/abs/2007.01434)
- 논문 주장: 어떤 모델 선택 기준에서도 ERM의 평균을 1점 넘게 개선한 방법은 없다. 예를 들어 training-domain validation에서 ERM 67.0, CORAL 67.2, Mixup 67.1이고, oracle에서는 ERM 68.9, MMD 69.4다 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- 논문 주장: 모델 선택 전략이 없는 DG 알고리즘은 불완전하다. 모델 선택 기준은 training-domain validation, leave-one-domain-out CV, test-domain(oracle) 세 가지다. leave-one-domain-out은 학습·시험 도메인이 하나의 도메인 메타분포에서 나온다고 가정한다. 실험에서는 training-domain validation이 leave-one-domain-out보다 여러 데이터셋에서 나았다 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)
- 반론(미검증): 이후 연구가 instance-wise보다 domain-wise CV가 DG 모델 선택에 낫다고 주장했다는 요약이 검색 결과에 있었다. 원문은 확인하지 못했다 — [검색 결과 링크 arXiv 2202.00563](https://arxiv.org/pdf/2202.00563v1.pdf). 확신도 낮음.

**P4 — HAR 착용 위치 다양성과 비지도 DA**
- 서지: Youngjae Chang, Akhil Mathur, Anton Isopoussu, Junehwa Song, Fahim Kawsar. "A Systematic Study of Unsupervised Domain Adaptation for Robust Human-Activity Recognition." Proc. ACM IMWUT, vol. 4, no. 1, article 39, 2020. DOI: 10.1145/3380985. 확신도 높음 — [KAIST DSpace](https://dspace.kaist.ac.kr/handle/10203/280531?mode=full)
- 논문 주장: 기존 딥러닝 HAR 모델은 센서 착용 위치 변화에 강건하지 않다 — [TU Delft repository](https://repository.tudelft.nl/record/uuid:873ec965-586d-40f5-9495-5406c18d386a)
- 논문 주장: 비지도 DA 기법 3개를 HAR 데이터셋 4개에서 평가했다. 이 기법들은 데이터에 대한 암묵적 가정에 의존하므로 만능 해법으로 볼 수 없다 — [TU Delft 파일](https://repository.tudelft.nl/file/File_b71b0e61-647e-4ed2-b856-6e6645a08fdc). 구체 수치는 이번 조사에서 확인하지 못했다.

**P5 — HAROOD 벤치마크**
- 서지: Wang Lu, Yao Zhu, Jindong Wang. "HAROOD: A Benchmark for Out-of-distribution Generalization in Sensor-based Human Activity Recognition." arXiv:2512.10807(v1 2025-12-11, v3 2025-12-31). Comments에 "Accepted by KDD 2026"이라고 적혀 있다. 게재본 DOI는 미확인. 확신도 중간 — [arXiv](https://arxiv.org/abs/2512.10807)
- 규모: 데이터셋 6개, 비교 기법 16개, CNN·Transformer 구조, 모델 선택 프로토콜 2개. OOD 시나리오는 cross-person, cross-position, cross-dataset, cross-time 4종이다 — [arXiv](https://arxiv.org/abs/2512.10807)
- 논문 주장: 어떤 단일 기법도 다른 기법보다 일관되게 낫지 않다 — [arXiv](https://arxiv.org/abs/2512.10807)
- 2차 출처 요약: MLDG, DANN, CORAL 같은 OOD 기법이 단순 ERM을 넘지 못할 수 있다는 서술이 본문에 있다는 검색 요약이 있다. 직접 확인하지는 못했다 — [arXiv HTML](https://arxiv.org/html/2512.10807v2). 확신도 낮음.

### Inferences (우리 추론)
- **교수님의 트레이드오프 질문에 대한 문헌상 답:** 대형 벤치마크(P1, P5)에서는 "특별한 DG 기법"이 pooled ERM을 거의 이기지 못한다. 즉 정교한 정렬 기법보다 **특징 설계(물리 기반·상대 특징)와 정직한 모델 선택**이 성능을 좌우한다. 그러므로 발표에서 "공통 물리 기준 pooled 모델"을 1안으로 두고, "도메인 분기 모델"과 같은 nested CV 틀에서 비교한 결과를 보여주는 구성이 문헌과 맞는다.
- **비교 설계 제안(비용 낮음~중간):**
  1. M0: 도메인 지시자만 쓴 모델. 이미 AUC 0.58로 측정했다.
  2. M1: pooled + 공통 상대 특징.
  3. M2: pooled + 도메인별 z-score.
  4. M3: 도메인별 분리 모델(real 전용, sim 전용).
  5. M4: pooled + 도메인 지시자 상호작용항.
  
  모두 같은 outer 6-fold×10 반복으로 평가하고, 중앙값 AUC와 [5, 95]% 구간을 낸다. **도메인 내 AUC를 따로 보고**해야 한다. 혼합 AUC는 도메인별 성공률 차이 때문에 부풀거나 줄 수 있다(M0이 0.58인 이유).
- **leave-one-domain-out의 함정(우리 데이터 특유):**
  - 도메인이 2개라 fold가 2개뿐이고 분산 추정이 불가능하다.
  - 성공 정의가 다르다. real은 텀블러가 서 있는지, sim은 큐브가 크게 회전·기울었는지다. 그래서 LODO 실패가 곧 모델 실패를 뜻하지는 않는다.
  - real은 왼손만, sim은 오른손만 써서 손과 도메인이 완전히 교락되어 있다. 따라서 LODO는 "미러 변환 + 공통 특징이 도메인 간에 전이되는가"를 보는 **보조 진단**으로만 쓰고, 주 모델 선택은 도메인을 층화한 nested CV로 하는 것이 P1의 권고(training-domain validation이 대체로 낫다)와도 맞는다.
- 분리 모델(M3)은 도메인당 표본이 43~48개라 inner 5-fold에서 fold당 학습 표본이 약 29~32개다. 분산이 커지므로 정규화를 강하게 하는 단순 모델(L2 로지스틱, 얕은 트리)로 제한해야 한다.

### Gaps
- "물리 기반 sim-to-real 특징 대 학습 특징"을 직접 비교한 논문은 이번 조사에서 찾지 못했다.
- HAR 교차 위치·기기 연구에서 "도메인별 분리 모델 대 pooled 모델"을 소표본으로 비교한 수치는 찾지 못했다. P4 본문 수치도 확인하지 못했다.
- domain-wise CV를 지지하는 후속 연구(Li, Gouk, Hospedales 2022로 추정)는 원문을 확인하지 못해 서지를 "미확인"으로 둔다.

---

## A3. 단순 신호 통계로 real/sim 판별, 분기의 정당성

### Takeaway
이 질문을 직접 다룬 논문은 찾지 못했다. 다만 우리 데이터에서는 샘플링 간격(30 Hz 대 9.3 Hz)이 공지로 유지가 보장된 결정적 단서다. 그래서 판별 자체는 "학습"이 아니라 "규칙"이고, 분기의 정당성은 A2의 nested CV 비교로 입증해야 한다.

### Cited Findings
- 문헌 근거 없음. 프로젝트 공지에 따르면 테스트에서도 Real 약 30 Hz, Sim 약 9.3 Hz가 유지된다(프로젝트 루트 `AGENTS.md`의 2026-12-11 갱신 항목, 외부 출처 아님).
- 일반 근거: DomainBed의 leave-one-domain-out 가정(도메인이 메타분포에서 나옴)은 도메인이 2개이고 성질이 뚜렷이 다르면 성립하기 어렵다 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01434)

### Inferences (우리 추론)
- **판별 규칙:** 중앙 샘플 간격 dt_med가 60 ms보다 작으면 real, 아니면 sim으로 본다. 보조 단서로 state–action 추종 상관(real 0.86~0.98, sim 0.03~0.80)과 손가락 최대 closure(real 약 1.57 rad, sim 0.48~1.10 rad)를 둔다. 세 단서가 일치하지 않으면 로그를 남기고 dt를 우선한다. 비용은 낮음(반나절 미만)이다.
- **보조 단서의 위험:** 추종 상관과 closure 범위는 성공·실패와도 관련될 수 있다. 판별에 쓰면 라벨 정보가 판별기로 새어 나갈 수 있으므로, 판별은 dt 단독이 가장 깨끗하다.
- **분기가 합리적인 조건:** ① 분기 신호가 라벨과 독립적인 수집 조건(샘플링 주기)이고, ② 분기 후 모델이 같은 특징 집합을 쓰되 정규화 통계나 임계값만 다르며(AdaBN식 "가벼운 분기"), ③ nested CV에서 pooled 대비 도메인 내 AUC가 개선될 때다. 이 세 조건을 발표에서 명시하는 것을 권장한다.
- **작업 손과 도메인의 분리:** 판별기에 손(좌/우) 정보가 들어가면 안 된다. 교수님 시나리오(real-오른손, sim-왼손)에서 무너지기 때문이다. 미러 정규화(B1~B3) 뒤에 도메인을 판별하거나, 판별에 dt만 쓰면 이 문제를 피할 수 있다.

### Gaps
- 샘플링 주기나 추종 오차로 sim/real을 판별하는 방법을 다룬 동료심사 논문은 찾지 못했다.
- 테스트 시 샘플이 하나씩 들어오면 test-time 통계(AdaBN식 target 통계)를 쓸 수 없다. 학습 도메인 통계를 고정해 쓰는 방식이 문헌적으로 검증되었는지는 확인하지 못했다.

---

## B1. 로봇·인간 동작의 좌우 미러 데이터 증강

### Takeaway
로봇 학습에서 미러 증강은 "상태·행동을 관절 순열 + 부호 반전으로 변환해 데이터를 복제"하는 방식으로 정착했다. ICRA 2024(P6)는 증강이 손실 기반 대칭 강제보다 빨리 수렴하고 행동을 개선한다고 보고했다. 양팔 조작에서는 CoRL 2025(P7)와 arXiv 2026(P8)이 한쪽 시연을 반대쪽으로 미러해 쓴다. 우리처럼 분류 문제에서는 "증강"보다 "정규화"(모든 에피소드를 한쪽 손 좌표로 통일)가 더 단순하고 같은 효과를 낸다.

### Cited Findings
**P6 — Symmetry Considerations for Learning Task Symmetric Robot Policies**
- 서지: Mayank Mittal, Nikita Rudin, Victor Klemm, Arthur Allshire, Marco Hutter. ICRA 2024 채택. arXiv:2403.04359(2024-03-07). DOI: 미확인. 확신도 높음 — [arXiv](https://arxiv.org/abs/2403.04359v1)
- 논문 주장: 대칭 불변성을 넣는 두 방법인 데이터 증강과 mirror loss를 비교했다. 증강 쪽이 더 빨리 수렴하고 학습된 행동이 나아졌다. on-policy에서 증강 표본을 쓰는 이론적 근거도 제시했다 — [arXiv](https://arxiv.org/abs/2403.04359v1)
- 논문 수치(Table I, 목표당 500회, vanilla PPO에서 PPO+aug로): CartPole 수익 −2.507→−1.928, 변동 0.353→0.003. ANYmal-Climb 15.544→17.462, 변동 1.022→0.124. ANYmal-Push 16.331→18.373, 변동 2.255→0.424. Trifinger-Repose 2153.343→2285.125, 변동 75.752→7.884. "변동"은 대칭적으로 동등한 목표 사이의 최대 수익 차이다 — [arXiv HTML](https://arxiv.org/html/2403.04359v1)
- 논문 주장(한계): 실제 로봇은 페이로드 불균형과 액추에이터 마모 때문에 완전히 대칭이 아니다. 관절별 순열·부호 규칙은 본문에 명시되지 않았다 — [arXiv HTML](https://arxiv.org/html/2403.04359v1)

**P7 — MirrorDuo**
- 서지: Zheyu Zhuang, Ruiyu Wang, Giovanni Luca Marchetti, Florian T. Pokorny, Danica Kragic. "MirrorDuo: Reflection-Consistent Visuomotor Learning from Mirrored Demonstration Pairs." CoRL 2025, PMLR vol. 305, pp. 2391–2408. DOI: 미확인. 확신도 높음 — [PMLR](https://proceedings.mlr.press/v305/zhuang25a.html)
- 논문 주장: 각 시연을 미러해 짝을 만든다("collect one, get one for free"). 이미지, 고유감각(proprioception), 6-DoF 말단 행동에 적용한다. 행동 복제나 diffusion policy에 증강으로 붙이거나 반사 등변 네트워크의 사전 구조로 쓸 수 있다. 시연이 한쪽 작업공간에만 있어도 0~5개의 target 시연으로 미러 작업공간에 기술을 전이한다 — [PMLR](https://proceedings.mlr.press/v305/zhuang25a.html)

**보조 — On Learning Symmetric Locomotion (MIG 2019)**
- 서지: Farzad Abdolhosseini 외(UBC, UC Berkeley). ACM SIGGRAPH Motion, Interaction and Games(MIG) 2019. 공저자 전체 목록과 DOI는 미확인. 확신도 중간 — [UBC 페이지](https://cs.ubc.ca/~van/papers/2019-MIG-symmetry); [PDF](https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf)
- 논문 주장: 대칭을 넣는 4가지 방법을 비교했다. DUP(대칭 짝 튜플 복제), LOSS(보조 손실), NET(네트워크 구조), PHASE(보행 위상)다. 운동학 기반 접근에서는 가용 모션 데이터를 모두 미러해 데이터셋을 사실상 두 배로 만드는 것이 흔하다. 대칭 정책이 대칭 결과를 보장하지는 않는다 — [PDF](https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf)

### Inferences (우리 추론)
- **증강 대 정규화:** 우리 과제는 정책 학습이 아니라 에피소드 분류다. 모든 오른손 에피소드를 왼손 좌표로 미러하는 **정규화(canonicalization)**를 쓰면 모델이 손을 볼 수 없으므로, 교수님의 "real-오른손, sim-왼손" 질문에 구조적으로 답할 수 있다. 미러 복제 증강은 표본을 2배로 보이게 할 뿐이다. 같은 에피소드의 원본과 미러본이 다른 CV fold에 들어가면 누수가 생기므로, 쓴다면 **에피소드 단위 그룹 CV**가 필수다. 비용: 정규화는 낮음, 증강은 낮음(누수 방지 포함).
- **비대칭 위험(P6 한계와 같은 맥락):** 실제 로봇 좌우 팔의 영점 오프셋, 마모, 케이블 차이 때문에 미러한 오른팔 궤적이 왼팔 궤적과 분포가 같다는 보장은 없다. 우리 데이터에서는 손과 도메인이 교락되어 있어 이 비대칭을 따로 측정할 수 없다는 점을 발표에서 한계로 밝혀야 한다.
- **손가락 관절:** 손가락 closure 관절은 대개 미러 시 부호가 그대로다(굽힘은 굽힘). 그래도 thumb_aux처럼 외전·회전 성격의 관절은 축 방향에 따라 반전이 필요할 수 있으므로 B3 방법으로 URDF 축을 확인해야 한다.

### Gaps
- 스켈레톤 행동 인식(CVPR 등)에서 좌우 flip 증강의 효과를 정량 보고한 논문은 이번 조사에서 확보하지 못했다.
- P7의 고유감각·행동 미러 공식 세부(말단 자세 반사 방식)는 PDF 본문을 확인하지 못했다.

---

## B2. 좌우 불변 표현, 양팔 데이터에서 작업 팔·손 자동 검출

### Takeaway
작업 팔을 모션 에너지 등으로 자동 검출하는 방법을 직접 다룬 논문은 이번 조사에서 찾지 못했다. 좌우 불변 표현으로는 P7·P8처럼 "반사 등변/불변 구조" 또는 "미러 정규화"가 쓰인다. 우리 데이터에는 규칙 기반 검출(관절 이동량 + 손가락 closure 변화량)이 충분하다고 판단하지만, 이는 문헌이 아니라 데이터 관찰에 근거한 추론이다.

### Cited Findings
- 반사 등변 정책의 사전 구조로 미러 시연 쌍을 쓸 수 있다 — [MirrorDuo, PMLR](https://proceedings.mlr.press/v305/zhuang25a.html)
- 2차 출처 요약(원문 미확인): EquiBim은 관측을 좌우 교환 버전과 짝지어 양측 등변성을 강제하고, 네트워크 구조 변경 없이 기존 모방학습 파이프라인에 붙는다고 한다. SiMDex는 사람 손 시연에서 무작위 좌우 미러로 손잡이(handedness) 편향을 줄인다고 한다 — [검색 결과: SiMDex arXiv 2608.04196](https://arxiv.org/pdf/2608.04196). 확신도 낮음(서지 미확인).
- P8(RoboSTD)은 단일 팔 정책의 팔 편향을 정량화했다. RoboTwin π0 기준 Bias Gap이 28.3→13.0 pp, Density Gap이 45.8%→25.6%로 줄었다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)

### Inferences (우리 추론)
- **작업 손 검출 규칙(비용 낮음):** 왼팔·오른팔 각각에서 (a) 7관절 state 경로 길이 Σ|Δq|, (b) 손가락 closure 범위 max−min을 계산한다. 둘 다 큰 쪽을 작업 손으로 본다. 두 지표가 엇갈리거나 두 팔 모두 움직이면 "모호"로 표시해 로그에 남긴다. 샘플링 주기가 다르므로 경로 길이는 10 Hz 공통 격자로 보간한 뒤 계산해야 도메인 편향이 없다.
- **검증:** 현재 데이터에서는 real=왼손, sim=오른손이라 검출 규칙이 100% 맞더라도 "도메인을 맞힌 것"과 구별되지 않는다. 그래서 **합성 테스트**를 권장한다. real 에피소드를 오른손으로 미러해 만든 가짜 "real-오른손"과, sim을 왼손으로 미러한 가짜 "sim-왼손"에 대해 ① 검출이 맞는지, ② 분류 점수가 원본과 같은지(미러 불변성)를 확인한다. 이는 교수님 질문에 대한 직접적인 시연이 된다. 비용은 낮음이다.
- 미러 정규화 뒤 쓰는 특징(closure 정규화, 비율, 상대 시간)은 원래 좌우 불변이다. 따라서 B3의 부호 규칙이 맞기만 하면 모델 입력에서 손 정보가 사라진다.

### Gaps
- 양팔 데이터에서 활성 팔을 자동 검출하는 방법(모션 에너지 기반)을 다룬 동료심사 논문은 찾지 못했다.
- EquiBim, SiMDex의 정확한 서지와 venue는 미확인이다.

---

## B3. 관절공간 미러와 작업공간(FK) 미러의 일치 검증, URDF 축 방향에 따른 부호 결정

### Takeaway
RoboSTD(P8, arXiv)가 이 문제를 정확히 공식화했다. 관절 미러는 q̃ = Λq이고, Λ의 각 부호는 "반대 팔의 대응 관절 축이 원래 축의 반사 Sv와 같으면 −1, −Sv와 같으면 +1"이다. 이 부호는 관절 이름(pitch/yaw/roll)이 아니라 URDF의 축 방향과 장착 자세로 정해진다. 작업공간에서는 위치 p̃ = Sp, 자세 R̃ = SRS다. 논문은 FK 수치 검증은 하지 않았다. 따라서 **우리 URDF로 FK 일치 검사를 직접 하는 것이 필수**이고 비용은 낮다.

### Cited Findings
**P8 — RoboSTD**
- 서지: Hongyu Wu, Chong Liu, Shaoxuan Xie, Shaqi Luo, Hanyu Feng, Shihan Wu, Guocai Yao. "RoboSTD: Zero-Shot Single-to-Dual Transfer via Sagittal Mirroring for Bimanual Learning." arXiv:2610.36685v1 [cs.RO], DOI 10.48550/arXiv.2610.36685. venue 없음(동료심사 미확인). 확신도 중간(arXiv 전용) — [arXiv HTML](https://arxiv.org/html/2610.36685v1)
- 논문 주장(관절 매핑): q̃ = Λq, Λ = diag(λ₁…λₙ), λᵢ ∈ {+1, −1}. 대응 관절 축 v_i^{k̄}가 −S v_i^k이면 +1, S v_i^k이면 −1이다. 축 정의가 같은 동형(isomorphic) 팔에서는 pitch류(반사로 축이 뒤집힘)가 +1, yaw·roll류(반사로 축이 그대로)가 −1이다. 물리적으로 거울상인 팔은 Λ = −I다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)
- 논문 주장(조건): 관절 매핑은 "관절 순서가 같고 영점 자세가 미러 호환인, 운동학적으로 대칭인 팔"에만 적용된다. pitch·yaw·roll이라는 용어는 좌표계와 관절 축 정의에 따라 달라진다. 부호 행렬은 로봇 URDF에 명시된 관절 축 방향에서 유도한다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)
- 논문 주장(말단 자세): p̃ = Sp, R̃ = SRS. S R(v,θ) S = R(Sv, −θ)이므로 축은 반사되고 각도 부호는 반전된다. 같은 시상면 반사로 위치와 자세가 일관되게 변환된다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)
- 논문 수치: RoboTwin 10개 작업(π0) 성공률이 Single-Arm 39.1%, RoboSTD 66.5%, Oracle 67.6%다. 실제 로봇 저협응 작업 평균은 40.0%→77.3%다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)
- FK 검증: 논문에는 FK 기반 수치 검사가 없다. 일관성은 축-각 반사 항등식으로 해석적으로 논증했다 — [arXiv HTML](https://arxiv.org/html/2610.36685v1)

**P9 — On discrete symmetries of robotics systems**
- 서지: Daniel Ordoñez-Apraez 외. "On discrete symmetries of robotics systems: A group-theoretic and data-driven analysis." Robotics: Science and Systems(RSS) 2023. arXiv:2302.10433. 공저자 전체와 DOI는 미확인. 후속 저널판 "Morphological Symmetries in Robotics"(IJRR 2025, arXiv:2402.15552)가 있다. 확신도 중간 — [arXiv](https://arxiv.org/abs/2302.10433v3); [arXiv 2402.15552](https://arxiv.org/abs/2402.15552)
- 논문 주장: 시스템의 형태 대칭군을 식별하고 고유감각·외부감각 데이터의 대칭을 특성화하는 이론·실무 틀을 제시한다. 이를 데이터 증강과 G-등변 신경망으로 활용한다 — [arXiv](https://arxiv.org/abs/2302.10433v3)
- 도구: MorphoSymm 라이브러리(GitHub, PyPI `morpho-symm`)를 제공한다. 새 로봇을 추가하려면 URDF 위치를 이슈로 요청한다는 README 안내가 있다. 즉 임의 URDF 자동 처리는 문서상 확인되지 않았다 — [GitHub](https://github.com/Danfoa/MorphoSymm); [PyPI](https://pypi.org/project/morpho-symm/)

### Inferences (우리 추론) — 우리 미러 규칙 검증 절차
- **현재 계획 "x축·z축 회전 관절 부호 반전"의 의미:** 몸통 좌표에서 좌우 방향이 y축이고(S = diag(1, −1, 1)), 좌우 팔의 URDF 축이 같은 방향으로 정의되어 있다면 P8의 규칙과 정확히 일치한다. x(roll류)와 z(yaw류) 축 관절은 Sv = v이므로 −1, y(pitch류) 축 관절은 Sv = −v이므로 +1이다. 그러나 **Alice M1 URDF에서 오른팔 축이 이미 거울상으로 정의되어 있다면 부호가 바뀐다**(예: 어깨 roll 축이 왼팔 +x, 오른팔 −x로 정의되었다면 λ = +1). 그러므로 관절 이름이 아니라 URDF 축 벡터로 판정해야 한다.
- **자동 부호 결정(비용 낮음, 반나절 미만):** 각 관절 쌍 (left_i, right_i)에 대해 base 좌표계에서 영점 자세의 관절 축 벡터 v_L, v_R을 FK로 구한다. v_R ≈ S·v_L이면 λ = −1, v_R ≈ −S·v_L이면 λ = +1로 둔다. 어느 쪽에도 해당하지 않으면(내적 절댓값 < 0.99) 미러 비호환으로 경고한다. `urdf_alice_m1/`는 읽기 전용이므로 파싱만 하고 수정하지 않는다. 프로젝트에는 이미 `CLAUDE/src/robot/kinematics.py`와 `left_arm_chain.json`, `right_arm_chain.json`(torso_link 기준 FK)이 있으므로 이를 재사용하면 된다. 기존 `strict5.py`의 "오른팔 거울" 구현도 이 검사로 확인할 수 있다.
- **FK 일치 검사(비용 낮음):** 왼팔 관절 범위 안에서 무작위 q를 1000개 이상 뽑는다. 각 q에 대해 오른팔을 Λq로 놓고 다음 오차를 계산한다.
  - 위치 오차: ‖p_R(Λq) − S·p_L(q)‖
  - 자세 오차: angle(R_R(Λq)ᵀ · S·R_L(q)·S)
  
  최대·95분위 오차가 수 mm·수 도 이내면 통과로 본다. 영점 오프셋(어깨 장착 위치의 비대칭, 영점 자세 차이)이 있으면 상수 오프셋으로 드러나므로, 이 경우 q̃ = Λq + c 형태의 보정이 필요하다. 실제 데이터에 대해서도 오른손 sim 에피소드의 미러 말단 궤적이 왼손 작업공간(상자 위치 근처)에 놓이는지 그림으로 확인한다.
- **입력 범위:** 미러 뒤 관절값이 왼팔 관절 한계(URDF limit) 밖으로 나가는지 확인한다. 한계가 비대칭이면(예: 왼팔 [−1.0, 2.5], 오른팔 [−2.5, 1.0]) 미러 정규화가 맞다는 보조 증거다.
- **state와 action 모두에 같은 Λ를 적용**해야 한다(P8도 같은 Λ를 상태와 행동에 적용한다). 그래야 state–action 추종 특징이 미러 전후에 같다.
- **MorphoSymm(P9)은 개념만 참고:** Alice M1이 라이브러리에 등록되어 있지 않을 가능성이 높고 설정 비용이 크다(비용 중간~높음). 위의 자체 FK 검사가 더 가볍다.

### Gaps
- P8은 arXiv 전용(2026-10 생성 PDF)이라 동료심사 여부를 확인하지 못했다. 공식 자체는 표준 반사 기하(S R S)라 신뢰할 만하다고 판단하지만, 인용할 때는 arXiv로 표시해야 한다.
- 관절공간 미러를 FK로 수치 검증한 절차를 명시한 동료심사 논문은 찾지 못했다. 위 검사 절차는 우리 제안이다.
- Alice M1 URDF의 실제 좌우 축 정의는 이번 웹 조사 범위 밖이라 확인하지 않았다. 다음 구현 단계에서 `urdf_alice_m1/`를 파싱해 확인해야 한다.
