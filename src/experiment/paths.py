"""실행 위치와 무관한 기준 경로. 모든 경로는 저장소 루트(PROJECT_ROOT) 기준이다.
저장소 밖의 폴더(팀프로젝트 상위 폴더 등)는 참조하지 않는다."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]          # 저장소 루트
DATA_ROOT = PROJECT_ROOT / "dataset" / "26_2_machinelearning_1st_data_real"   # 1차 real 원본(읽기 전용)
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"                 # 염승민 저장소와 같은 고정 분할
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"                # 실험 설정 JSON
OUTPUT_ROOT = PROJECT_ROOT / "output_v2"                     # 실행 결과(Git 제외)


def create_run_dir(experiment_name, started):
    run_dir = OUTPUT_ROOT / experiment_name / started.strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
