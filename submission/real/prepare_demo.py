"""Build a separate, runnable copy of team-eros-alice-m1-demo. Never modifies the source."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
OVERLAY = HERE / "overlay"
RESULT_FIELDS = '''
    grasp_s: float | None = None
    opening_s: float | None = None
    cluster_id: str = ""
    cluster_label: str = ""
    cluster_distance: float | None = None
    cluster_status: str = "not_run"
    cluster_error: str = ""
    path_length_rad: float | None = None
    pre_speed_rad_s: float | None = None
    open_duration_s: float | None = None
    open_peak_speed_rad_s: float | None = None
    smoothness_sparc: float | None = None
    relative_height_cm: float | None = None
    horizontal_speed_cm_s: float | None = None
    angular_speed_deg_s: float | None = None
    smoothness_score: float | None = None
    height_score: float | None = None
    horizontal_score: float | None = None
    rotation_score: float | None = None
    motion_score: float | None = None
    quality_score: float | None = None
    quality_status: str = "not_run"
    quality_error: str = ""
'''
CONFIG_PATHS = '''    def optional_file(*keys: str) -> Path | None:
        value = data
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return ROOT / value if isinstance(value, str) and value.strip() else None

    return DemoConfig(timestamp, float(scale), mapping, parsed, output_directory, output_filename, paths,
                      real_cluster_path=optional_file("clustering", "real", "artifact_path"),
                      real_quality_path=optional_file("quality", "config_path"))'''


def replace_one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"연결 위치를 확인하세요. 기준 버전 f0f479a, 대상 {old.strip()}")
    return text.replace(old, new)


def edits(source: Path) -> dict[str, str]:
    root = source / "src/inference"
    config, result, pipeline = [(root / f"{part}.py").read_text(encoding="utf-8")
                                for part in ("config", "result", "pipeline")]
    if "real_cluster_path" in config or "motion_score:" in result or "evaluate_real(" in pipeline:
        raise ValueError("이미 연동된 코드이거나 같은 출력 필드가 있습니다.")
    minimum = "    minimum_frames: int = 2"
    config = replace_one(config, minimum, minimum + "\n    real_cluster_path: Path | None = None"
                         + "\n    real_quality_path: Path | None = None")
    config = replace_one(config, "    return DemoConfig(timestamp, float(scale), mapping, parsed, output_directory, output_filename, paths)", CONFIG_PATHS)
    last = "    classification_error: str = ''"
    result = replace_one(result, last, last + "\n" + RESULT_FIELDS.rstrip())
    # Both readers must receive the same file when the caller's cwd is outside the demo.
    pipeline = replace_one(pipeline, "for file in input_files(path):", "for file in input_files(path.resolve()):")
    where = "from .classification import classify"
    pipeline = replace_one(pipeline, where, where + "\nfrom real_motion.integration import evaluate_real")
    end = "                    result.classification_error = str(exc)"
    pipeline = replace_one(pipeline, end, end + '\n                if result.domain == "Real":'
                           + "\n                    evaluate_real(frame, selection.hand, config, result)")
    return {"config.py": config, "result.py": result, "pipeline.py": pipeline}


def build(source: Path, dest: Path) -> None:
    source, dest = source.resolve(), dest.resolve()
    if dest.exists() or dest.is_relative_to(source) or dest.is_relative_to(OVERLAY):
        raise ValueError("원본 폴더 외부의 새 출력 경로를 지정하세요.")
    changes = edits(source)
    for name in ("main.py", "artifacts/real/model.joblib", "config/demo.json", "config/column_mapping.json",
                 "alice_m1_urdf/alice_m1.urdf", "src/inference/classification.py"):
        if not (source / name).is_file():
            raise ValueError(f"필수 파일이 없습니다. {name}")
    additions = [p.relative_to(OVERLAY) for p in OVERLAY.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    for name in ("artifacts/real/clustering.joblib", "config/quality.json",
                 "src/real_motion/integration.py", "src/real_motion/signals.py",
                 "src/real_motion/scoring.py", "tests/test_real_motion.py", "demo.cmd"):
        if Path(name) not in additions:
            raise ValueError(f"Real 패키지 파일 누락. {name}")
    for path in additions:
        if (source / path).exists():
            raise ValueError(f"기존 파일과 충돌합니다. {path}")
    dest.mkdir(parents=True)
    for name in ("src", "artifacts", "config", "alice_m1_urdf", "tests"):
        shutil.copytree(source / name, dest / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for name in ("main.py", "demo", "pyproject.toml", "requirements.txt", ".gitignore", "AGENTS.md"):
        if (source / name).is_file():
            shutil.copy2(source / name, dest / name)
    for path in additions:
        (dest / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OVERLAY / path, dest / path)
    for name, text in changes.items():
        (dest / "src/inference" / name).write_text(text, encoding="utf-8", newline="\n")
    # Keep the original POSIX entrypoint test and exercise the Windows launcher on Windows.
    test = dest / "tests/test_demo_pipeline.py"
    if test.is_file():
        launcher = test.read_text(encoding="utf-8")
        launcher = launcher.replace("str(ROOT / 'demo'), '--help'",
                                    "str(ROOT / ('demo.cmd' if sys.platform == 'win32' else 'demo')), '--help'")
        test.write_text(launcher, encoding="utf-8", newline="\n")
    if (HERE / "README.md").is_file():
        shutil.copy2(HERE / "README.md", dest / "README.md")
    print(f"Real 데모 사본 생성 완료  {dest}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="기존 팀 데모 루트")
    cli.add_argument("--dest", type=Path, required=True, help="생성할 새 사본 폴더")
    args = cli.parse_args()
    try:
        build(args.source, args.dest)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
