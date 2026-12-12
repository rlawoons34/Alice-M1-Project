# 에피소드 목록(manifest) — 만든 뒤 수정 금지

`sim_2nd.csv`: 2차(sim) 데이터 43개(실패 26 / 성공 17). `src/dataset_split/build_sim_manifest.py`(CLAUDE 작업 폴더에만 있음, 저장소 미포함)로 2026-12-03에 폴더(팀 폴더의 `26_2_machinelearning_2nd_data/data/{fail,success}`, 저장소의 `dataset/26_2_machinelearning_2nd_data_sim/`과 파일 내용 동일)에서 한 번 만들었다.

| 열 | 뜻 |
|---|---|
| episode_id | 데이터 폴더(`dataset.data_root`) 기준 상대 경로. data/splits와 같은 형식(`fail/episode_000011.csv`) |
| path | 저장소 루트 기준 경로(사람이 찾을 때). 저장소 이식 때 이 열만 저장소 경로로 바꿈 |
| label | 0 = 실패(fail 폴더), 1 = 성공(success 폴더). data/splits와 같은 인코딩(확인함) |
| ep_no | 파일명의 에피소드 번호(진단 전용, 모델 입력 금지) |

라벨은 교수님 제공 원래 라벨이다(애매한 사례 재판정 전). 라벨을 바꾸면 새 파일을 만들고 실험 번호를 올린다.

## 관찰 기준 목록 (2026-12-12, exp08·exp09용)

> 두 번째 관찰자는 관찰을 마칠 때까지 아래 파일을 열지 않는다.

| 파일 | 내용 |
|---|---|
| `sim_2nd__obs_agree__jaehun.csv` | 원래 라벨과 영상 관찰이 일치하는 23개(성공 12 / 실패 11). 라벨은 원래 라벨 그대로. exp08·exp09의 주 판정 표본(b) |
| `sim_2nd__obs_relabel__jaehun.csv` | 관찰 결과로 라벨을 정한 31개(성공 18 / 실패 13). 관찰자 한 명이라 **잠정**(c) |

규칙은 `src/dataset_split/build_obs_label_manifests.py`에 있다. 사람이 판정한 관찰표에 정해진 규칙만 적용한다.
