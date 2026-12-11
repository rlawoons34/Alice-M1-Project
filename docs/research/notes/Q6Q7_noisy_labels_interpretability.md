# Q6·Q7: 소표본 노이즈/모호 라벨 처리 + 원인(pre)·결과(post) 분리형 실패 분류기 설명

조사일: 2026-12-11. 조사 범위: (A) N≈43에서 라벨 노이즈와 모호 라벨 다루기, (B) 사람이 말한 기준이 모델 동작을 설명한다는 것을 보이는 방법과 원인/결과 피처 분리.
표기 규칙: **[논문]** = 논문이나 공식 초록에 적힌 내용. **[추론]** = 우리 프로젝트에 맞춰 내가 해석한 것. 신뢰도 = 서지·내용 확인 정도(높음/중간/낮음). "미확인" = 이번 조사에서 1차 출처로 확인하지 못함.
이미 확보한 문헌(Varma & Simon 2006, Varoquaux 2018, Early Failure Detection in Humanoid Manipulation, FINO-Net)은 다시 요약하지 않는다.

---

## (A) 소표본(N≈43)에서 노이즈·모호 라벨을 어떻게 다루고, 어떤 재라벨링 절차가 방어 가능한가

### Takeaway
N≈43에서 직접 쓸 수 있는 것은 "교차검증 out-of-fold 예측으로 의심 사례 찾기"(Brodley & Friedl 1999의 consensus filter, Northcutt et al. 2021의 per-class threshold)와 "instance hardness로 클래스 겹침 사례 표시"(Smith et al. 2014) 정도다. 이 방법들은 **재검토할 후보를 고르는 용도로만** 쓰고, 최종 재라벨은 미리 적어 둔 영상 기준으로 2명이 blind로 판정한 결과를 따라야 순환 논리를 피할 수 있다. soft label, 노이즈에 강한 deep learning, 노이즈 전이행렬 추정은 개념만 참고한다.

### Cited Findings

#### A1. Brodley & Friedl (1999) — Identifying Mislabeled Training Data  〔핵심 1순위〕
- 서지: Carla E. Brodley, Mark A. Friedl. *Journal of Artificial Intelligence Research* 11:131–167, 1999. DOI 10.1613/jair.606. arXiv:1106.0219(재게시본). 신뢰도 **높음** — [JAIR](https://jair.org/index.php/jair/article/view/10238), [arXiv](https://arxiv.org/abs/1106.0219)
- 문제/데이터 [논문]: 여러 학습 알고리즘을 노이즈 필터로 써서 잘못 라벨된 학습 샘플을 찾아 제거한다. single-algorithm, majority-vote, consensus 필터 세 가지를 라벨 오류가 잦은 데이터셋 5개에서 평가했다 — [arXiv abstract](https://arxiv.org/abs/1106.0219)
- 논문 수치 [논문]: 필터링은 "noise levels up to 30 percent"까지 분류 정확도를 유의하게 높였다 — [arXiv abstract](https://arxiv.org/abs/1106.0219)
- 핵심 주장 [논문]: consensus 필터는 보수적이다. 좋은 데이터를 덜 버리는 대신 나쁜 데이터를 더 남긴다. majority-vote 필터는 나쁜 데이터를 더 잡지만 좋은 데이터도 더 버린다. **데이터가 부족하면 consensus, 풍부하면 majority-vote를 권한다** — [arXiv abstract](https://arxiv.org/abs/1106.0219)
- 필터 구성 [논문, 일부만 확인]: 학습 데이터 일부로 만든 분류기로 나머지 샘플의 라벨 오류 여부를 검사한다(교차검증식 구성). 몇 fold로 나눴는지는 이번 조사에서 본문으로 확인하지 못했다 — [arXiv](https://arxiv.org/pdf/1106.0219)
- 프로젝트 매핑 [추론]: 이미 돌리는 repeated nested CV(outer 6-fold ×10)에서 에피소드별 OOF 예측을 모은다. **LR과 shrinkage LDA 두 모델이 모두, 10번 반복 중 과반에서** 주어진 라벨과 반대로 예측한 에피소드만 "의심" 후보로 둔다(consensus 규칙). 후보는 자동으로 뒤집지 않고 영상 재검토 목록에만 올린다.
- 비용: **낮음**(반나절). OOF 예측을 이미 만들고 있다면 집계만 하면 된다.
- N≈45 위험 [추론]: (1) 모델이 피처 5개짜리 선형 모델이라, 의심 후보는 라벨 오류뿐 아니라 "우리 피처로 설명되지 않는 진짜 실패/성공"일 수도 있다. (2) 모델 예측으로 라벨을 뒤집은 뒤 같은 모델로 성능을 평가하면 성능이 부풀려진다(순환). 그래서 판정은 반드시 영상 기준으로 한다.

#### A2. Northcutt, Jiang, Chuang (2021) — Confident Learning  〔핵심 2순위〕
- 서지: Curtis Northcutt, Lu Jiang, Isaac Chuang. "Confident Learning: Estimating Uncertainty in Dataset Labels." *JAIR* 70, 2021. DOI 10.1613/jair.1.12125. arXiv:1911.00068. 신뢰도 **높음** — [JAIR](https://jair.org/index.php/jair/article/view/12125)
- 문제/데이터 [논문]: 데이터셋 라벨 오류를 찾고 특성화한다. 노이즈 데이터 pruning, 확률 임계값을 이용한 counting으로 노이즈 추정, 샘플 순위 매기기를 결합한다. class-conditional noise를 가정해 "주어진 라벨 × 실제 라벨" 결합분포를 추정하며, provably consistent하다고 주장한다. CIFAR, MNIST, Amazon Reviews, ImageNet에서 실험했다 — [JAIR abstract](https://jair.org/index.php/jair/article/view/12125)
- 핵심 절차 [논문]: out-of-sample 예측확률은 미리 계산하며 예로 교차검증을 든다(CIFAR는 "four-fold cross-validation", Amazon Reviews는 5-fold). 클래스별 임계값 t_j는 "the expected (average) self-confidence for each class"다. 즉 라벨이 j인 샘플들의 p(j) 평균이다. pruning 방식은 Prune by Class(PBC), Prune by Noise Rate(PBNR), C+NR(둘 다 걸린 것만 제거), 그리고 baseline인 C_confusion이 있다 — [ar5iv 전문](https://ar5iv.labs.arxiv.org/html/1911.00068)
- 논문 수치 [논문]: CIFAR에서 최신 노이즈 라벨 학습법 7개보다 나았다. ImageNet에서 "645 missile images are mislabeled as their parent class projectile"이라는 클래스 겹침을 추정했다 — [JAIR abstract](https://jair.org/index.php/jair/article/view/12125)
- 프로젝트 매핑 [추론]: 결합분포 추정과 대규모 pruning은 N=43에서 불안정하므로 쓰지 않는다. **임계값 규칙 하나만 빌린다.** 성공 라벨 17개의 OOF p(success) 평균을 t_succ, 실패 라벨 26개의 OOF p(fail) 평균을 t_fail로 둔다. "주어진 라벨의 OOF 확률 < 그 클래스 t, 그리고 반대 클래스 확률 ≥ 반대 클래스 t"인 에피소드를 의심 후보로 둔다. A1의 consensus 조건과 AND로 묶으면 더 보수적인 후보 목록이 된다. 그림은 x축 OOF p(success), 색은 원래 라벨, 세로선 두 개는 t_succ와 t_fail, 영상상 모호 태그는 별도 마커로 그린다.
- 비용: **낮음**(반나절). cleanlab을 쓸 필요 없이 numpy 몇 줄이면 된다.
- N≈45 위험 [추론]: 클래스당 표본이 17/26이라 t_j 자체의 분산이 크다. 반복 CV 10회에서 나온 t_j 범위를 함께 보고한다. "provably consistent"는 표본이 충분할 때의 성질이므로 발표에서 근거로 쓰지 않는다.

#### A3. Smith, Martinez, Giraud-Carrier (2014) — Instance Hardness  〔핵심 3순위〕
- 서지: Michael R. Smith, Tony Martinez, Christophe Giraud-Carrier. "An instance level analysis of data complexity." *Machine Learning* 95:225–256, 2014. DOI 10.1007/s10994-013-5422-z. 신뢰도 **높음** — [mlanthology](https://mlanthology.org/mlj/2014/smith2014mlj-instance/), [DOI](https://www.doi.org/10.1007/S10994-013-5422-Z)
- 문제/데이터 [논문]: 데이터셋 64개의 인스턴스 19만여 개를 널리 쓰이는 학습 알고리즘 9개로 분류했다. 어떤 인스턴스가 왜 오분류되는지 분석하고, 인스턴스 수준 hardness 측도를 제안했다 — [mlanthology abstract](https://mlanthology.org/mlj/2014/smith2014mlj-instance/)
- 핵심 결과 [논문]: **class overlap이 instance hardness의 주요 원인**이다. hardness 정보를 학습 과정에 넣어 클래스 겹침의 영향을 줄이는 방법을 제시했다. 초록에는 hard 인스턴스 비율 수치가 없다 — [mlanthology abstract](https://mlanthology.org/mlj/2014/smith2014mlj-instance/)
- 프로젝트 매핑 [추론]: 에피소드별 hardness를 "여러 학습기(LR, shrinkage LDA, kNN k=3, decision stump)와 반복 CV 전체에서 오분류된 비율"로 정의한다. 그 값을 영상상 모호 태그와 교차표로 비교한다. **모호 태그가 붙은 에피소드의 hardness가 높게 나오면 "모호하다"는 판단이 데이터에서도 클래스 겹침으로 보인다는 근거가 된다.** 그림은 pre 피처 2개 산점도에 hardness를 색으로 칠한다.
- 비용: **낮음~중간**(반나절~1일).
- N≈45 위험 [추론]: 학습기를 여러 개 쓸수록 비교가 늘어난다. hardness는 기술 통계로만 쓰고 가설 검정 대상으로 삼지 않는다. 원 논문은 대규모 benchmark 결과라 N=43에 그대로 일반화되지 않는다.

#### A4. Frénay & Verleysen (2014) — 라벨 노이즈 서베이  〔배경·용어〕
- 서지: Benoît Frénay, Michel Verleysen. "Classification in the Presence of Label Noise: a Survey." *IEEE TNNLS* 25(5):845–869, 2014(온라인 2013-12-17). DOI 10.1109/TNNLS.2013.2292894. 신뢰도 **높음** — [UCLouvain](https://research.dial.uclouvain.be/handle/2078.5/254107), [Scilit](https://www.scilit.net/publications/4d0cdd2cbaad6b4f194da591838ef547)
- 내용 [논문]: 라벨 노이즈의 정의와 원인, 노이즈 유형 taxonomy, 영향, 그리고 label-noise-robust / cleansing / noise-tolerant 알고리즘을 정리한다. 라벨 노이즈를 "라벨 신뢰도 같은 추가 정보가 없는 잘못된 라벨"로 정의한다 — [검색 요약, UCLouvain 기록](https://research.dial.uclouvain.be/handle/2078.5/254107)
- 프로젝트 매핑 [추론]: 발표에서 세 갈래(robust 모델 / 데이터 정제 / 노이즈 모델링) 중 우리가 **정제(cleansing) + 민감도 분석**을 골랐다고 위치를 잡는 용도로 쓴다. 우리 상황은 "영상 판정이 애매한" 경우가 섞여 있어, 서베이가 말하는 무작위 오라벨보다는 클래스 경계 근처의 노이즈에 가깝다[추론]. 서베이 안의 세부 taxonomy 용어는 이번에 본문으로 확인하지 못했다(아래 Gaps).
- 비용: **낮음**(인용만).

#### A5. Chow (1970) — reject option  〔보조〕
- 서지: C. K. Chow. "On optimum recognition error and reject tradeoff." *IEEE Trans. Information Theory* 16(1):41–46, 1970. DOI 10.1109/TIT.1970.1054406. 신뢰도 **높음** — [Scilit](https://scilit.net/publications/658ce4ef3a82419c5e0f8499ced57d4f)
- 내용 [논문]: 최적 reject 규칙과, 오류확률과 reject 확률 사이의 일반 관계를 제시한다. 오류율을 reject 함수로부터 직접 계산할 수 있다고 한다 — [Scilit](https://scilit.net/publications/658ce4ef3a82419c5e0f8499ced57d4f). 후속 연구는 사후확률 추정에 오차가 있으면 Chow 규칙이 최적이 아니게 된다고 지적한다 — [검색 결과 요약](https://link.springer.com/content/pdf/10.1007/3-540-44522-6_89.pdf)
- 프로젝트 매핑 [추론]: 데모 테스트셋은 명확한 사례만 담으므로 reject는 데모 정확도를 올리는 장치가 아니다. 대신 **품질 점수 40–60 구간을 "판정 보류" 구간으로 정의하고, 학습셋에서 보류 비율과 보류 밖 정확도를 같이 보고하는** 정도가 적절하다. 모호 태그 에피소드가 그 구간에 몰리는지 보이면 A3과 같은 논리의 근거가 하나 더 생긴다.
- 비용: **낮음**. 위험: 보류 임계값을 CV 밖에서 고르면 낙관적 편향이 생긴다(Varma & Simon 2006과 같은 문제). 임계값은 고정값(예: 0.4/0.6)으로 미리 정해 둔다.

#### A6. Collins, Bhatt, Weller (2022) — 주석자별 soft label  〔개념만 참고〕
- 서지: Katherine M. Collins, Umang Bhatt, Adrian Weller. "Eliciting and Learning with Soft Labels from Every Annotator." *Proc. AAAI HCOMP* 10(1):40–52, 2022. arXiv:2207.00810. 신뢰도 **높음** — [AAAI OJS](https://ojs.aaai.org/index.php/HCOMP/article/view/21986), [arXiv](https://arxiv.org/abs/2207.00810)
- 내용 [논문]: 여러 주석자의 hard label을 모으는 대신 주석자 한 명 한 명에게서 soft label을 직접 받는다. 참가자 248명으로 CIFAR-10 테스트셋에 대한 CIFAR-10S를 만들었다. 기존 방법과 비슷한 성능을 훨씬 적은 주석자로 냈지만, 주석 1건당 시간은 더 걸렸다 — [arXiv abstract](https://arxiv.org/abs/2207.00810)
- 프로젝트 매핑 [추론]: deep net 학습 결과라 그대로 쓰지 않는다. 빌릴 아이디어는 **재라벨 시 각 판정자가 "성공/실패"와 함께 확신도(예: 확실/애매)를 기록하는 것**이다. 이 확신도는 학습 가중치로 쓰지 않고, 품질 점수와의 순위 상관 점검에만 쓴다(B3 참고).
- 비용: **낮음**(라벨 시트에 열 하나 추가).

#### A7. 주석자 일치도(Cohen's kappa)
- Cohen (1960), "A coefficient of agreement for nominal scales," *Educational and Psychological Measurement* 20(1):37–46. 서지는 기억에 의존했고 이번 조사에서 1차 출처로 확인하지 못했다. 신뢰도 **중간**, DOI **미확인**.
- 매핑 [추론]: 팀원 2명이 서로의 판정과 기존 라벨을 보지 않고 43개 영상을 다시 판정한다. 원래 라벨과의 일치율, 두 판정자 사이의 raw agreement와 Cohen's kappa를 보고한다.

### Inferences
- **권장 재라벨 절차(방어 가능한 최소 구성, 비용 합계 약 1일)** [추론]:
  1. **사전 규칙 문서화**: 모델 결과를 보기 전에 영상 기준을 글로 고정하고 날짜를 남긴다. 예: "release 후 물체가 목표 영역 안에서 N초 이상 정지하면 성공, 영역 밖이면 실패, 걸쳐 있거나 넘어졌다 다시 서거나 미끄러지는 중이면 모호". N초 같은 수치는 팀이 정한다. 이 규칙이 교수가 말한 "기준 설명"이 된다.
  2. **blind 2인 재판정**: 판정자 2명이 원래 라벨, 모델 출력, 서로의 판정을 보지 않고 {성공, 실패, 모호} 3값과 확신도를 기록한다. kappa와 raw agreement를 보고한다.
  3. **판정 결합 규칙(사전 고정)**: 두 사람이 같은 명확한 판정을 내리면 그 라벨을 쓴다. 한 명이라도 모호거나 둘이 다르면 "모호"로 둔다. 모호 판정을 억지로 성공/실패 중 하나로 정하지 않는다.
  4. **모델 기반 후보 표시(A1+A2)**: 재판정과 별개로, consensus + t_j 규칙에 걸린 에피소드를 표시한다. 이 목록은 "이 사례들을 영상으로 다시 봤다"는 감사 기록으로만 쓰고, 라벨을 바꾸는 근거로 쓰지 않는다.
  5. **민감도 분석(3종 보고)**: (a) 원래 라벨, (b) 재라벨, (c) 모호 제외. 데모 테스트셋이 명확한 사례만 담으므로 (c)가 데모 분포에 가장 가깝다. (a)~(c)에서 선택된 피처와 계수 부호가 같게 나오면 "결론이 재라벨에 좌우되지 않는다"고 말할 수 있다.
  6. **모호 사례 처리**: 학습에서는 (c) 방식으로 제외하거나, 재라벨 결과로 포함한 버전을 함께 돌린다. 가중치를 0.5로 주는 soft 방식은 선택 사항이며, 쓰더라도 민감도 분석 한 줄로만 보고한다.
- N=43에서 에피소드 1개를 뒤집으면 전체 정확도가 약 2.3%p 바뀐다(1/43). outer fold 하나에는 약 7개가 들어가 fold 단위로는 약 14%p가 바뀐다. 그래서 재라벨 개수와 대상 에피소드 ID를 전부 공개해야 한다 [추론].
- 노이즈 전이행렬 추정, co-teaching, label smoothing 같은 deep 계열 기법은 수천 개 이상의 샘플을 전제하므로 **개념만 참고**한다 [추론].

### Gaps
- Brodley & Friedl의 필터 구성 fold 수와 데이터셋 5개의 이름은 본문으로 확인하지 못했다(초록과 arXiv 메타데이터만 확인).
- Frénay & Verleysen의 세부 노이즈 taxonomy 명칭(예: NCAR/NAR/NNAR)은 본문을 열지 못해 확인하지 못했다. 발표에서 이 용어를 쓰려면 PDF를 직접 확인해야 한다.
- Cohen 1960의 DOI와 kappa 해석 기준(Landis & Koch 1977 등)은 이번 조사에서 1차 출처로 확인하지 못했다(미확인).
- 50개 미만 표본에서 consensus 필터나 confident learning을 검증한 peer-reviewed 연구는 찾지 못했다.

---

## (B-1) 소표본 tabular 피처용 해석 기법: 계수, PD/ICE, permutation importance, 규칙 기준

### Takeaway
피처 5개짜리 LR/LDA에서는 모델이 본래 해석 가능한 구조이므로(Rudin 2019의 주장), 사후 설명 도구보다 **표준화 계수 + fold별 부호 안정성 + CV 안 drop-and-refit importance**가 정직하고 싸다. permutation importance는 피처끼리 상관이 있으면 외삽 때문에 오해를 낳는다(Hooker et al. 2021). ICE는 비선형 모델이나 상호작용 점검용이라 선형 모델에서는 역할이 작다.

### Cited Findings

#### B1. Rudin (2019) — 고위험 결정에는 처음부터 해석 가능한 모델  〔논거〕
- 서지: Cynthia Rudin. "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead." *Nature Machine Intelligence* 1(5):206–215, 2019. DOI 10.1038/s42256-019-0048-x. arXiv:1811.10154. 신뢰도 **높음** — [Nature](https://www.nature.com/articles/s42256-019-0048-x), [arXiv](https://arxiv.org/abs/1811.10154v3)
- 주장 [논문]: 의료, 형사사법 같은 고위험 결정에 black box를 쓰고 사후 설명을 붙이는 것은 잘못된 접근이며, 처음부터 해석 가능한 모델을 설계해야 한다 — [Duke Scholars 요약](https://scholars.duke.edu/publication/1454259)
- 매핑 [추론]: "왜 LR/shrinkage LDA에 피처 5개만 쓰나"라는 질문에 답하는 인용이다. 성능 수치 근거는 아니다(Perspective 논문). 비용 **낮음**.

#### B2. Hooker, Mentch, Zhou (2021) — permutation은 외삽을 강요한다  〔핵심〕
- 서지: Giles Hooker, Lucas Mentch, Siyu Zhou. "Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance." *Statistics and Computing* 31, article 82, 2021. DOI 10.1007/s11222-021-10057-z. arXiv:1905.03151(초기 제목 "Please Stop Permuting Features"). 신뢰도 **높음** — [Springer](https://link.springer.com/article/10.1007/s11222-021-10057-z), [arXiv](https://arxiv.org/abs/1905.03151)
- 주장 [논문]: 피처끼리 의존성이 있으면 hold-out 데이터에서 그 의존을 깨뜨리는 permute-and-predict 방법은 모델을 표본이 희박한 영역으로 보내 외삽하게 만든다. 그 결과 variable importance와 partial dependence plot 모두에서 상관된 피처를 크게 과대평가할 수 있다. 대안으로 관심 피처를 "mute"한 뒤 성능 변화를 재라고 권하며, 이를 위해서는 모델을 추가로 학습해야 한다 — [검색 요약, arXiv/ANU 기록](https://researchportalplus.anu.edu.au/en/publications/unrestricted-permutation-forces-extrapolation-variable-importance/)
- 매핑 [추론]: 관절 궤적 피처(예: release 직전 손목 높이와 팔꿈치 각)는 서로 상관될 가능성이 크다. **outer fold마다 피처 k를 뺀 4-피처 모델을 다시 학습하고 OOF log-loss/AUC 증가량을 importance로 쓴다(drop-column, refit).** LR이라 재학습 비용이 거의 없다. 같은 표에 permutation importance도 넣고, 두 값이 크게 다르면 상관 때문이라고 설명한다. 사전에 pre 피처 사이 상관행렬(Spearman)을 함께 보인다.
- 현 파이프라인과의 관계 [추론]: CLAUDE.md 기준으로 `permutation_importance: true` 옵션은 바깥 Test마다 피처 하나를 10번 섞은 AUC 감소(그림 10)를 계산한다. 이 값은 Hooker et al.이 지적한 외삽 문제를 그대로 안고 있다. drop-and-refit을 보조 지표로 함께 두는 것을 권한다. 구현하려면 변경안과 승인 절차를 따른다.
- 비용: **낮음~중간**(반나절~1일). 주의: 피처 선택이 fold 안에서 이뤄지므로 fold마다 선택된 피처가 다를 수 있다. importance는 "선택된 fold에서만" 집계하고 선택 빈도를 같이 적는다.
- N≈45 위험 [추론]: test fold가 약 7개라 fold별 AUC 차이는 잡음이 크다. 반복 10회 × 6 fold의 분포(중앙값, IQR)로 보고하고, 개별 fold 값은 해석하지 않는다.

#### B3. Goldstein, Kapelner, Bleich, Pitkin (2015) — ICE plot
- 서지: "Peeking Inside the Black Box: Visualizing Statistical Learning With Plots of Individual Conditional Expectation." *Journal of Computational and Graphical Statistics* 24(1):44–65, 2015. DOI 10.1080/10618600.2014.907095. arXiv:1309.6392. 저자 순서가 출처마다 다르다(arXiv는 Goldstein이 제1저자, MaRDI 기록은 Bleich가 먼저). 신뢰도 서지 **높음** / 저자 순서 **중간** — [arXiv](https://arxiv.org/abs/1309.6392), [MaRDI](https://portal.mardi4nfdi.de/wiki/Publication:97213)
- 내용 [논문]: ICE plot은 관측치마다 예측값 대 피처 곡선을 하나씩 그린다. 평균 곡선인 Friedman의 PDP가 가리는 이질적 효과를 드러내는 것이 목적이다. R 패키지 ICEbox로 구현했다 — [arXiv](https://arxiv.org/abs/1309.6392)
- 매핑 [추론]: 상호작용이 없는 LR에서는 logit 공간의 ICE 곡선이 모두 평행 직선이라 새 정보가 없다. 확률 공간에서는 각 에피소드의 sigmoid 위 위치만 다르다. 그래서 ICE 대신 **"주 기준 피처(x) 대 OOF 예측확률(y) 산점도 + 적합된 sigmoid + 라벨 색 + 모호 태그 마커"** 한 장이면 충분하다. ICE는 비선형 비교 모델(예: 얕은 트리)을 덧붙일 때만 쓴다. Hooker et al.의 지적대로 PDP/ICE도 상관 피처에서 외삽 문제가 있다.
- 비용: **낮음**.

#### B4. Molnar, *Interpretable Machine Learning* (책)
- 서지: Christoph Molnar, *Interpretable Machine Learning* (온라인 책, christophm.github.io/interpretable-ml-book). 판/연도는 이번 조사에서 확인하지 못했다(**미확인**). 신뢰도 **중간**.
- 관련 내용(1차 확인 출처는 책 본문이 아님): permutation feature importance(PFI)는 모델 오차에 기반하므로 기본은 unseen test 데이터로 계산하고, 학습 데이터로 계산하면 과적합된 피처가 중요해 보일 수 있다 — [LMU 'Limitations of IML Methods' 책 11장](https://slds-lmu.github.io/iml_methods_limitations/pfi-data.html). 표준 PFI는 피처 의존을 무시해 외삽으로 잘못된 해석을 낳을 수 있어 conditional PFI가 대안으로 제시된다 — [Molnar et al. 관련 논문, arXiv 2006.04628](https://pdf.arxiv.org/pdf/2006.04628)
- 매핑 [추론]: importance는 outer test fold에서만 계산한다는 규칙을 인용할 때 쓴다. 책 장 번호와 문구를 인용하려면 직접 확인해야 한다.

### Inferences
- **"기준이 모델을 설명한다"를 보이는 체크 묶음(모두 비용 낮음, 합계 약 1일)** [추론]:
  1. **표준화 계수 + 부호 안정성**: 각 outer fit(60개)에서 z-score 기준 계수를 기록하고 "피처별 선택 빈도 / 부호가 기준 방향과 일치한 비율 / 계수 중앙값과 IQR"을 표로 보인다. 기준이 "release 직전 X가 작을수록 실패"라면 부호 일치율이 100%에 가까워야 한다.
  2. **규칙-모델 일치도**: 사람이 말한 기준을 단일 피처 임계 규칙(decision stump)으로 만든다. 임계값은 inner CV에서 정한다. OOF 기준으로 stump 예측과 모델 예측의 일치율과 Cohen's kappa를 보고한다. 일치율이 높고, 둘이 다른 에피소드가 대부분 모호 태그이거나 hardness가 높은 사례라면 "모델은 사실상 우리 기준대로 동작한다"는 주장이 선다.
  3. **drop-and-refit importance(B2)**: 기준 피처를 빼면 성능이 가장 크게 떨어지는지 확인한다.
  4. **반사실(counterfactual)**: LR은 결정경계가 초평면이라, 실패 에피소드가 경계를 넘으려면 피처 k가 얼마나 바뀌어야 하는지 닫힌 형태로 계산된다(Δx_k = −logit/β_k, 다른 피처는 고정). 이 값을 물리 단위(예: cm, deg)로 바꾸고, 실제 성공 에피소드의 분포 범위 안에 있는지 확인한다(B-2의 Diehl & Ramirez-Amaro 아이디어).
  5. **사례 연구 그림 4종**: 확실한 정답(성공/실패 각 1), 오분류 1, 모호 1. 관절 궤적에 release 시점을 세로선으로 표시하고, pre 구간만 음영 처리한다.
- 선형 모델에서 SHAP 값은 "계수 × (x − 평균)"과 같다는 성질이 알려져 있지만(피처 독립 가정), 이번 조사에서 원문(Lundberg & Lee 2017)을 확인하지 않았다(**미확인**). SHAP을 따로 쓸 이득은 작다. 그림이 필요하면 "계수 × 표준화 편차" 막대그래프로 대신하고, 그 이유를 적는다.
- monotonic constraint: LR에서는 계수 부호 제약과 같다. 부호 안정성이 이미 100%라면 제약을 걸 필요가 없다. 제약을 걸면 "기준대로 강제했다"는 비판을 받을 수 있으므로 쓰지 않기를 권한다 [추론].

### Gaps
- 소표본 CV에서 drop-column importance와 permutation importance를 정면 비교한 peer-reviewed 연구는 찾지 못했다.
- "사람이 말한 규칙과 모델 예측의 일치도"를 해석 타당성 지표로 공식 제안한 1차 논문은 이번 조사에서 확보하지 못했다. 위 2번 체크는 내 추론이다.
- Molnar 책의 판, 연도, 장 번호는 확인하지 못했다.

---

## (B-2) 로봇 실패 설명에서 원인과 증상을 구분한 연구

### Takeaway
peer-reviewed 연구 중 우리와 가장 가까운 것은 Diehl & Ramirez-Amaro(2022, RA-L)의 **인과 베이지안 네트워크 기반 contrastive 설명**이다. 실패한 실행을 "성공했을 가장 가까운 파라미터"와 비교해 설명한다. REFLECT(CoRL 2023)는 RGB-D, 오디오, LLM이 필요하므로 **개념만 참고**한다. 다만 "실패 원인"과 "관측된 증상"을 계층적으로 나눈다는 발상은 발표 프레이밍에 쓸 수 있다.

### Cited Findings

#### B5. Diehl & Ramirez-Amaro (2022) — Why did I fail?  〔핵심〕
- 서지: Maximilian Diehl, Karinne Ramirez-Amaro. "Why Did I Fail? A Causal-Based Method to Find Explanations for Robot Failures." *IEEE Robotics and Automation Letters* 7(4):8925–8932, 2022. DOI 10.1109/LRA.2022.3188889. arXiv:2204.04483. 신뢰도 **높음** — [arXiv](https://arxiv.org/abs/2204.04483v2), [Chalmers](https://research.chalmers.se/en/publication/531300)
- 문제/데이터 [논문]: 시뮬레이션 실행 데이터에서 인과 베이지안 네트워크를 학습하고, 실패가 나면 contrastive 설명을 만든다. 실패한 행동의 변수 값과 "성공했을 가장 가까운 값"을 breadth-first search로 찾아 비교한다. 과제는 큐브 쌓기와 구 떨어뜨리기다 — [arXiv abstract](https://arxiv.org/abs/2204.04483v2)
- 논문 수치 [논문]: 학습한 인과 모델의 sim2real 정확도는 큐브 쌓기 70%, 구 떨어뜨리기 72%다. 설명 예시는 "the upper cube was stacked too high and too far to the right of the lower cube"이다 — [arXiv abstract](https://arxiv.org/abs/2204.04483v2)
- 후속: "A Causal-based Approach to Explain, Predict and Prevent Failures in Robotic Tasks"(arXiv 2209.05255, 2022)는 실패를 사전에 예측하는 방향으로 확장했다. 게재지는 **미확인** — [arXiv](https://arxiv.org/abs/2209.05255v1)
- 매핑 [추론]: (1) 설명 변수가 행동 파라미터(놓는 위치, 높이)라 원인 변수다. 우리의 pre 피처와 같은 위치에 있다. (2) 설명 형식인 "X가 너무 높고 오른쪽이었다"를 우리 반사실 체크(B-1 Inferences 4번)의 문장 템플릿으로 쓴다. 예: "이 실패 에피소드는 release 직전 손 높이가 성공 에피소드 중앙값보다 N cm 높았다." (3) 인과 그래프 학습 자체는 N=43으로 무리이므로 **개념만 참고**한다. 대신 "release 시점 이전 변수만 원인 후보"라는 시간 순서 제약을 우리의 인과 가정으로 명시한다.
- 비용: 아이디어 차용은 **낮음**. 인과 BN을 실제로 학습하면 **높음**이고 권하지 않는다.
- 위험 [추론]: 우리 피처는 시뮬 궤적의 상관 패턴이므로 "원인"이라고 부르려면 개입 실험이 필요하다. 발표에서는 "원인 후보(pre-event)"나 "선행 지표"라고 표현하는 편이 안전하다.

#### B6. Liu, Bahety, Song (2023) — REFLECT  〔개념만 참고: 비전·LLM 필요〕
- 서지: Zeyi Liu, Arpit Bahety, Shuran Song. "REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction." *CoRL 2023*, PMLR 229:3468–3484. arXiv:2306.15724. 신뢰도 **높음** — [PMLR](https://proceedings.mlr.press/v229/liu23g.html), [arXiv](https://arxiv.org/abs/2306.15724v3)
- 내용 [논문]: RGB-D, 오디오, 로봇 상태 데이터를 3단계 추상화의 계층적 요약으로 바꾸고, 이 요약으로 LLM에 실패 설명과 수정 계획을 질의한다. RoboFail 데이터셋은 AI2THOR 시뮬레이션 실패 시연 100개와 UR5e 실제 실패 시연 30개로 이루어진다 — [검색 요약, arXiv/PMLR](https://arxiv.org/abs/2306.15724v3)
- 매핑 [추론]: 관절 CSV만 쓰는 우리에게는 적용할 수 없다. 빌릴 아이디어는 "실행을 하위 단계(접근 → 파지 → 운반 → 놓기 → 놓은 뒤)로 나누고 실패가 어느 단계에서 처음 드러나는지 본다"는 계층 구조다. 우리의 pre/during/post 태깅이 그 축소판이라고 위치를 잡을 수 있다.
- 비용: **낮음**(인용·프레이밍만).

### Inferences
- 두 논문 모두 "실패 설명은 결과 관측(post)이 아니라 행동 단계의 변수(pre)를 가리켜야 쓸모 있다"는 방향이다. Diehl은 이를 명시적 행동 파라미터로, REFLECT는 실패 단계 위치 찾기로 구현한다. 이는 우리가 품질 점수에 pre 피처만 넣는 설계의 정당화로 인용할 수 있다 [추론].

### Gaps
- 관절 proprioception만으로 manipulation 실패를 분류하면서 원인/증상을 명시적으로 나눈 peer-reviewed 연구는 이번 조사(검색 약 13회)에서 새로 찾지 못했다. 이미 확보한 "Early Failure Detection in Humanoid Manipulation"과 FINO-Net이 가장 가까운 사례로 보인다.
- REFLECT 본문의 "failure localization" 세부 정의와 수치는 이번 조사에서 직접 확인하지 않았다.

---

## (B-3) post 피처 누설(label in disguise)을 피하고, 기준이 모델을 설명함을 검증하기

### Takeaway
Kaufman et al.(2012, ACM TKDD)은 누설을 "예측 시점에 정당하게 쓸 수 없는 타깃 정보의 유입"으로 정의하고 learn-predict separation과 인과 그래프 관점을 제시한다. 우리의 pre/during/post 태깅은 이 정의를 시간 축으로 구현한 것이다. 검증에서는 **pre-only, post-only, all 세 모델을 같은 nested CV로 비교**해, post 피처가 라벨을 거의 그대로 담고 있는지(라벨 위장)를 수치로 보여야 한다.

### Cited Findings

#### B7. Kaufman, Rosset, Perlich, Stitelman (2012) — Leakage in data mining  〔핵심〕
- 서지: Shachar Kaufman, Saharon Rosset, Claudia Perlich, Ori Stitelman. "Leakage in data mining: Formulation, detection, and avoidance." *ACM Transactions on Knowledge Discovery from Data* 6(4), article 15, 2012. DOI 10.1145/2382577.2382579. 학회판: KDD 2011, pp. 556–563, DOI 10.1145/2020408.2020496(Stitelman 제외 3인). 신뢰도 **높음** — [DOI](https://www.doi.org/10.1145/2382577.2382579), [dblp(KDD판)](https://dblp.org/rec/conf/kdd/KaufmanRP11.html)
- 내용 [논문]: 누설은 데이터마이닝 문제에서 "정당하게 쓸 수 없어야 할" 타깃 정보가 들어오는 것이다. INFORMS 2010, IJCNN 2011 같은 대회에서 누설 논란이 있었다. 데이터 관리 방식과 "learn-predict separation"으로 누설을 피할 수 있고, 인과 그래프 모델링 개념에 기반한 관점도 제시한다 — [검색 요약, TKDD/IUCC 기록](https://cris.iucc.ac.il/en/publications/leakage-in-data-mining-formulation-detection-and-avoidance-2/)
- 매핑 [추론]:
  - 과제마다 "예측 시점"을 정의한다. (i) 성공/실패 분류는 사후 판정이라 post 피처를 써도 누설이 아니다. (ii) 품질 점수는 "release 순간까지의 동작이 얼마나 좋았나"를 재는 것이므로 예측 시점이 release다. post 피처는 이 과제에 대해 누설이다. 이 구분을 슬라이드 한 장에 표로 보인다.
  - **세 모델 비교**: 같은 outer split에서 pre-only, post-only, all을 학습한다. post-only가 거의 완벽하면 post 피처는 "결과를 다시 측정한 것", 즉 라벨 위장이다. pre-only의 성능이 "원인으로 설명 가능한 몫"이다. all과 pre-only의 차이는 사후 관측이 더해 준 몫이다.
  - **시간 경계 점검**: release 시점 검출이 라벨을 보고 정해지면 안 된다(예: 실패 에피소드에서만 다른 규칙 사용). 검출 규칙을 라벨 없이 정의했다는 것과 검출된 release 시점 분포가 성공/실패에서 어떻게 다른지를 함께 보인다.
  - **post 피처의 다른 교란 [추론, 내부 기록 근거]**: CLAUDE.md의 exp06 기록에 따르면 sim에서 post_omega 단독 AUC는 0.667이지만, 에피소드 번호와의 상관이 +0.72이고 장면 B를 구분하는 AUC가 0.845다. post 피처는 라벨 위장뿐 아니라 수집 순서나 장면 같은 교란도 실어 나를 수 있다. 세 모델 비교 때 번호 기준선과 장면 구분 AUC를 함께 보고해야 하는 이유가 여기에 있다.
  - **피처 선택은 fold 안에서**: 이미 그렇게 하고 있다면 그 점을 learn-predict separation의 사례로 명시한다.
- 비용: **낮음**(반나절). 세 모델 비교는 기존 파이프라인에서 피처 목록만 바꿔 돌리면 된다.
- N≈45 위험 [추론]: 세 모델 사이 AUC 차이는 반복 CV 분포로 보고하고, 그 차이에 대해 유의성 주장은 하지 않는다(Varoquaux 2018의 오차막대 논점, 이미 확보). release 시점 검출 오차가 pre/post 경계를 흐리면 "pre" 피처에 결과 정보가 조금 섞일 수 있다. 경계에서 ±k 프레임 버퍼를 두고 버퍼 크기를 바꿔 결과를 비교하는 민감도 점검을 권한다.

### Inferences
- **"기준이 모델을 설명한다"를 보이는 최종 증거 묶음(제안)** [추론]:
  1. 사전 규칙과 2인 blind 재판정(kappa) → 라벨의 합리성 (A).
  2. pre-only, post-only, all 비교 → 품질 점수가 결과가 아니라 원인을 본다는 증거 (B-3).
  3. 계수 부호 안정성, 선택 빈도, drop-and-refit importance → 모델이 기준 피처에 의존한다는 증거 (B-1).
  4. stump 규칙과 모델의 OOF 일치도, 불일치 사례가 모호·hard 사례에 몰리는지 → 기준과 모델의 정합 (B-1, A3).
  5. 반사실 Δx를 물리 단위로 보이고 사례 연구 그림 → 사람이 읽을 수 있는 설명 (B-2).
  6. 원래 라벨, 재라벨, 모호 제외 민감도 → 결론이 재라벨에 좌우되지 않음 (A).
- 품질 점수(0–100)의 타당성 점검 [추론]: 판정자 확신도로 순위를 만든다(확실 실패 < 모호 < 확실 성공). OOF 품질 점수와 이 순위의 Spearman 상관을 보고한다. 모호 사례가 중간 점수에 놓이면 "점수가 사람의 연속적 판단을 반영한다"는 근거가 된다. 이 확인에는 A6의 확신도 기록이 필요하다.

### Gaps
- "post-event 피처를 라벨 위장으로 진단"하는 절차를 로봇 실패 분류 맥락에서 직접 다룬 논문은 찾지 못했다. 위 세 모델 비교는 Kaufman et al.의 일반 정의에서 끌어낸 내 추론이다.
- faithfulness 평가 문헌(예: NLP의 Jacovi & Goldberg 2020)은 이번 조사에서 확인하지 않았다. tabular 선형 모델에는 직접 해당하지 않을 가능성이 크다고 본다(추론, 미확인).
