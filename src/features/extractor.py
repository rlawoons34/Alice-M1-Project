"""분할 목록(manifest)의 에피소드마다 선택한 특징을 계산해 1행씩 돌려준다.
특징 등록부는 네 곳이다: spatial.FEATURES(이벤트 grasp_done·t_r 기반), strict5.FEATURES(김세민 구간 분할 기반),
physics.FEATURES(공통 전처리 + 무차원 물리 특징, 12/11). cause.FEATURES(영상에서 본 실패 원인을 궤적으로 옮긴 특징, 12/12). physics·cause는 JSON의 arm 설정과 무관하게 CSV에서 환경·작업 손을 스스로 판별한다.
이벤트 검출은 spatial 특징을 요청할 때만 한다(exp01·exp02 경로는 그대로).
실패한 에피소드는 NaN과 사유(status_reason)를 남기고 계속한다.
data_root·arm은 실험 JSON의 dataset 항목에서 온다(없으면 1차 real 경로와 왼팔 = 기존 동작).
meta에 리스트를 주면 에피소드마다 형식·작업 팔·fps·구간 프레임 수 등을 한 줄씩 추가한다(진단용, 모델 입력 아님)."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.paths import DATA_ROOT
from features import cause, physics, spatial, strict5
from features.episode import get_block, load_episode
from features.events import find_events
from robot.kinematics import load_chain

REGISTRIES = (("spatial", spatial.FEATURES), ("strict5", strict5.FEATURES), ("physics", physics.FEATURES),
              ("cause", cause.FEATURES))
ALL_FEATURES = {n: v for _, reg in REGISTRIES for n, v in reg.items()}


def check_names(names):
    unknown = [n for n in names if n not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"등록되지 않은 특징: {unknown}. 사용 가능: {list(ALL_FEATURES)}")


def extract(manifest, names, feature_config, data_root=DATA_ROOT, arm="left", meta=None):
    check_names(names)
    sp_names = [n for n in names if n in spatial.FEATURES]
    s5_names = [n for n in names if n in strict5.FEATURES]
    ph_names = [n for n in names if n in physics.FEATURES]
    ca_names = [n for n in names if n in cause.FEATURES]
    objects = physics.load_objects() if ph_names else None
    chains = {"left": load_chain(arm="left"), "right": load_chain(arm="right")}
    prefer = feature_config.get("source", "state")
    hi = feature_config.get("event_hold_ratio", 0.9)
    rows = []
    for _, m in manifest.iterrows():
        row = dict(episode_id=m["episode_id"], label=m.get("label"), ep_no=None, source=None,
                   grasp_done=np.nan, t_r=np.nan, status="ok", status_reason="",
                   **{n: np.nan for n in names})
        ep = load_episode(Path(data_root) / m["episode_id"], m.get("label"), arm=arm)
        row["ep_no"] = ep["ep_no"]
        mrow = dict(episode_id=m["episode_id"], ep_no=ep["ep_no"], label=m.get("label"), ok=ep["ok"], n_rows=ep["n"],
                    format=ep["format"], arm=ep["arm"], arm_setting=arm, arm_rule=(ep["arm_evidence"] or {}).get("rule"),
                    arm_source=(ep["arm_evidence"] or {}).get("source"),
                    hand_variation_left=(ep["arm_evidence"] or {}).get("left", np.nan),
                    hand_variation_right=(ep["arm_evidence"] or {}).get("right", np.nan),
                    fps_loader=ep["fps"], has_state=ep["state"] is not None, has_action=ep["action"] is not None,
                    duration_s=float(ep["t"][-1] - ep["t"][0]) if ep["t"] is not None and len(ep["t"]) else np.nan)
        if meta is not None:
            meta.append(mrow)
        if not ep["ok"]:
            row.update(status="skipped", status_reason=ep["reason"])
            rows.append(row)
            continue
        reasons = []
        if sp_names:
            block, used = get_block(ep, prefer)
            row["source"] = used
            ev = find_events(block, hi=hi)
            row.update(grasp_done=ev["grasp_done"], t_r=ev["t_r"])
            if ev["found"]:
                row.update(spatial.compute(block, ep["fps"], ev, sp_names, strict5.pick_chain(chains, ep)))
            else:
                reasons.append("이벤트 미검출: " + ev["reason"])
        if s5_names:
            vals, why, kin = strict5.compute(ep, s5_names, chains, return_kin=True)
            row.update(vals)
            if kin is not None:
                mrow.update(strict5.phase_meta(kin))
            row["source"] = row["source"] or ("state" if ep["state"] is not None else None)
            if why:
                reasons.append("Strict5 " + why)
        if ph_names:
            vals, pmeta, why = physics.compute_file(Path(data_root) / m["episode_id"], objects)
            row.update({n: vals[n] for n in ph_names})
            mrow.update({f"physics_{k}": v for k, v in pmeta.items()})
            row["source"] = row["source"] or "state"
            if why:
                reasons.append("physics " + why)
        if ca_names:
            vals, why = cause.compute_file(Path(data_root) / m["episode_id"])
            row.update({n: vals[n] for n in ca_names})
            row["source"] = row["source"] or "state"
            if why:
                reasons.append("cause " + why)
        if reasons or any(not np.isfinite(row[n]) for n in names):
            row.update(status="skipped", status_reason="; ".join(reasons) or "특징 값 NaN")
        rows.append(row)
    return pd.DataFrame(rows)


def feature_definitions(names):
    out = {}
    for n in names:
        f = ALL_FEATURES[n]
        src = next(k for k, reg in REGISTRIES if n in reg)
        out[n] = dict(tag=f[1], unit=f[2], definition=f[3], plain=f[4], module=f"features.{src}")
    return out
