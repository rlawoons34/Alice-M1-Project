"""Replay experiments 11 and 12 against the inputs in this checkout."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
SCRIPTS = PACKAGE / "src" / "comparison"


def execute(script, config_file):
    subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPTS / script), str(config_file)],
        cwd=PACKAGE,
        check=True,
    )


def main():
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_%f")
    session = PACKAGE / "output_v2" / stamp
    settings = session / "experiments"
    settings.mkdir(parents=True)
    output = session / "baseline" / "batch_cv"
    for number, script in [(11, "mixed_direction_pfi.py"), (12, "mixed_pfi_pairs.py")]:
        original, = (PACKAGE / "experiments").glob(f"exp{number}__*.json")
        config = json.loads(original.read_text(encoding="utf-8"))
        if number == 11:
            config["repository"] = "../.."
            config["output_root"] = output.relative_to(PACKAGE).as_posix()
        else:
            parent, = output.glob("*/exp11__*__run.json")
            config["parent_run"] = parent.parent.relative_to(PACKAGE).as_posix()
        config_file = settings / original.name
        config_file.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        execute(script, config_file)
    print(output)


if __name__ == "__main__":
    main()
