"""제출용 저장소 루트에서 실행. 기본은 확인만 하며 --apply에 한해 파일을 추가한다."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile

BASE = Path(__file__).resolve().parent
ENTRY = "src/features/extractor.py"
OUTPUT = "artifacts/sim/model.joblib"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def install(root, model, apply):
    spec = json.loads((BASE/"install.json").read_text("utf-8"))
    if model not in spec["models"]:
        raise SystemExit("모델을 선택하세요. " + ", ".join(spec["models"]))
    for rel, sha in spec["sources"].items():
        p = root/rel
        if not p.is_file() or p.resolve() != p or digest(p.read_bytes().replace(b"\r\n", b"\n")) != sha:
            raise SystemExit(f"기준 버전과 다른 파일입니다. {rel} | {spec['demo'][:8]}")
    writes = {}
    for rel, sha in spec["files"].items():
        data = (BASE/rel).read_bytes()
        # Windows와 Linux의 텍스트 줄바꿈 차이는 무시하고, 모델은 원 바이트 그대로 확인합니다.
        verified = data if rel.endswith(".joblib") else data.replace(b"\r\n", b"\n")
        if digest(verified) != sha:
            raise SystemExit("패키지 파일이 변경되었습니다. " + rel)
        if not rel.startswith("overlay/"):
            continue
        dst = root/rel[8:]
        if dst.resolve() != dst or dst.exists() or dst.is_symlink():
            raise SystemExit("기존 파일은 유지합니다. 빈 사본에서 다시 실행하세요. " + str(dst))
        writes[dst] = data
    if model != "Quiet":
        writes[root/OUTPUT] = (BASE/"alternatives"/(model+".joblib")).read_bytes()
    entry = root/ENTRY
    original = entry.read_bytes()
    nl = b"\r\n" if b"\r\n" in original else b"\n"
    hook = b"    config.validate_feature_selection(names)" + nl
    snippet = nl.join(line[1:] for line in (BASE/"sim71.patch").read_bytes().splitlines()
                      if line.startswith(b"+") and not line.startswith(b"+++")) + nl
    updated = original.replace(hook, hook+snippet, 1)
    if digest(updated.replace(b"\r\n",b"\n")) != spec["after"]:
        raise SystemExit("패치 대조에 실패했습니다.")
    print(f"Sim {model} | 개발 35편 | 새 파일 {len(writes)}개 | 수정 {ENTRY}")
    if not apply:
        print("사전 확인 통과. 파일은 바꾸지 않았습니다.")
        return
    created = []
    temp = None
    try:
        for dst, content in writes.items():
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.open("xb") as f:
                created.append(dst)
                f.write(content)
        with tempfile.NamedTemporaryFile(delete=False, dir=entry.parent) as f:
            temp = Path(f.name)
            f.write(updated)
        if entry.read_bytes() != original:
            raise RuntimeError("적용 중에 원본이 변경되었습니다.")
        os.replace(temp, entry)
    except BaseException:
        if temp and temp.exists():
            temp.unlink()
        for dst in reversed(created):
            if dst.is_file() and dst.read_bytes() == writes[dst]:
                dst.unlink()
        raise
    print("적용 완료. tests/test_sim71.py와 입력 CSV를 확인하세요.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Quiet")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    install(Path.cwd().resolve(), args.model, args.apply)
