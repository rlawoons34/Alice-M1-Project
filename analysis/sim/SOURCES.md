# Sim 실험 출처

김세민의 로컬 기준 커밋은 `17f6ce6338e0792ac2305fb99635a53e400891c6`, 염승민의 기준 커밋은 `a9b63db7494f40fcb0f49265f8788a7800ac6efd`다. 아래 해시는 이식하기 전 파일의 SHA-256이다. 원본 출처 경로는 팀프로젝트 폴더 기준이다.

| 저장소 내 파일 (analysis/sim 기준) | 원본 출처 | 원본 SHA-256 |
|---|---|---|
| `assets/alice_m1.urdf` | `urdf_alice_m1/alice_m1_urdf/alice_m1.urdf` | `b8be8a2d6a554ad5545b483d71a21338c74c7ffbd844aa8d7aaa8d17eaeb7837` |
| `src/robot/joints.py` | `염승민/alice-action-project/src/robot/joints.py` | `ded656b5cf4789e4ff10e4a364fce1c97a9d0600f098690afea55d3dfbdf6167` |
| `src/models/kmeans.py` | `염승민/alice-action-project/src/models/kmeans.py` | `69b8ad907835326bd5958a22accb5ba15d18f8242ce789be3f0027e4f5bd2a52` |
| `src/visualization/pairwise.py` | `염승민/alice-action-project/src/visualization/pairwise.py` | `a1ee5385b1489bd6d2caaaa3c6f439b03a94585eacd8967b19f53b75e3d7ae7f` |
| `src/robot/alice_arm_fk.py` | `김세민/viz/alice_arm_fk.py` | `f2d39fdfb77d055017fbd0d19a35eec104a189a269b622bc9c3050a8345089a9` |
| `src/features/real_phases.py` | `김세민/viz/phases.py` | `3d36bacb16f15d882652756d01171dbc60c602f479bf8a9043f8704499af87ba` |
| `references/real_strict5/reference.csv` | `GPT/tests/fixtures/strict5_development_reference.csv` | `1df0b565728f679bcfde3b7a9ec04b9456d2f57e438f5f3a6ee493cfcecf2dc4` |
| `references/real_strict5/feature_validation.json` | `GPT/output_v2/baseline/batch_cv/20261203_020011_036535/feature_validation.json` | `5ee20744a85760009b745dd4892a4ebb6fe480896daeaf2697a6d92bded2379d` |
| `references/exp03/phase_diagnostics.csv` | `GPT/output_v2/baseline/batch_cv/20261203_021532_550459/phase_diagnostics.csv` | `613dcb510fc2a04a4ca1b58607392eae001adb04355758d9be7112b77b32a2d8` |
| `references/real_strict5/exp02__5feat_strict5__logreg-l2_vs_linear-svm_vs_rbf-svm_vs_knn_vs_tree__nested-cv5.json` | `GPT/experiments/exp02__5feat_strict5__logreg-l2_vs_linear-svm_vs_rbf-svm_vs_knn_vs_tree__nested-cv5.json` | `4c04b5297ef5d4ed0c8e1f6a4049009abc0e18850521f457d5922d814a0fd8cb` |

Real 분할 13개의 원본 해시는 `references/real_strict5/split_sha256.json`에 있다. Sim CSV는 팀 저장소의 dataset에서 직접 읽고 43개 파일의 SHA-256을 저장된 분할과 대조한다. 저장된 runs 두 폴더에는 최초 실행 당시 코드·설정 경로와 결과가 보존되어 있다.
