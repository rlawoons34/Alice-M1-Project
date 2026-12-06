# 기준값 (모델 입력 아님, 구현 대조용)

## strict5_semin_cfde247.csv
- 내용: 김세민 Strict5 특징 5개의 세민님 계산값 48행(`episode`, `label`, 특징 5열).
- 출처: GitHub diagolden-k/Alice-M1-pick-place-analysis, 커밋 `cfde2472cf6ed25186b88eff22c2540b08371680`
  - `viz/outputs/episode_phase_features.csv` → `approach_track_err_std`, `carry_right_vy_mean`
  - `ml/outputs/novel_physics_features/novel_physics_features.csv` → `novel_finger_sync_at_grasplift_mean`, `novel_lift_closure_slope`, `novel_post_release_omega_max`
- 만든 방법: `python src/check_strict5_reference.py --rebuild-reference tmp_reference/cfde247` (2026-12-03). 값은 바꾸지 않고 열만 골라 17자리로 저장.
- 쓰는 곳: `src/check_strict5_reference.py`, `tests/test_strict5.py`.
