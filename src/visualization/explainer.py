"""특징 설명 그림: 대표 성공·실패 에피소드 1개씩의 시간축(손가락, 손바닥 높이, 손바닥 y속도)에
grasp_done·t_r과 운반 구간을 표시해, 특징이 '어디서 무엇을' 재는지 보여 준다.
대표 = Development에서 놓기 상대 높이가 클래스 중앙값에 가장 가까운 에피소드."""
import numpy as np

from experiment.dataset import resolve as resolve_dataset
from features.episode import ARM_SL, get_block, load_episode
from features.events import find_events, finger_mean
from robot.kinematics import forward_kinematics, load_chain

SUCC, FAIL, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def _pick(dev, col):
    out = {}
    for lab in (1, 0):
        d = dev[dev.label == lab]
        out[lab] = d.iloc[(d[col] - d[col].median()).abs().argsort().iloc[0]]
    return out


def episode_timeline(dev, cfg, plt):
    col = "release_palm_height_rel_m" if "release_palm_height_rel_m" in dev else cfg["feature_names"][0]
    picks = _pick(dev, col)
    ds = resolve_dataset(cfg)
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.6), sharex="col")
    for c, lab in enumerate((1, 0)):
        r = picks[lab]
        ep = load_episode(ds["data_root"] / r.episode_id, lab, arm=ds["arm"])
        chain = load_chain(arm=ep["arm"])
        block, _ = get_block(ep, cfg["feature_config"].get("source", "state"))
        ev = find_events(block)
        gd, tr = int(ev["grasp_done"]), int(ev["t_r"])
        t = np.arange(len(block)) / ep["fps"]
        pos, _ = forward_kinematics(chain, block[:, ARM_SL])
        g = finger_mean(block)
        z = pos[:, 2] - pos[gd, 2]
        vy = np.gradient(pos[:, 1]) * ep["fps"]
        color = SUCC if lab == 1 else FAIL
        name = "Success" if lab == 1 else "Failure"
        series = [(g / g.max(), "finger closure (0=open, 1=closed)"),
                  (z * 100, "palm height vs grasp_done (cm)"),
                  (vy, "palm y-velocity (m/s)")]
        for k, (y, yl) in enumerate(series):
            ax = axes[k, c]
            ax.axvspan(t[gd], t[tr], color="#999999", alpha=0.12, lw=0)
            ax.plot(t, y, color=color, lw=2)
            for fr, nm in ((gd, "grasp_done"), (tr, "t_r (hand opens)")):
                ax.axvline(t[fr], color=INK, lw=1, ls="--")
                if k == 0:
                    ax.text(t[fr], 1.04, nm, fontsize=7.5, color=INK, ha="center")
            ax.set_ylabel(yl, fontsize=8)
        axes[1, c].annotate("", xy=(t[tr], z[tr] * 100), xytext=(t[tr], 0),
                            arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
        axes[1, c].text(t[tr], z[tr] * 50, f"  release height\n  = {z[tr]*100:.1f} cm", fontsize=8, color=INK, va="center")
        axes[1, c].axhline(0, color="#bbbbbb", lw=1)
        m = vy[gd:tr].mean()
        axes[2, c].hlines(m, t[gd], t[tr], color=INK, lw=2)
        axes[2, c].text(t[gd], m, f" mean over grey window = {m:.3f} m/s", fontsize=8, color=INK, va="bottom")
        axes[0, c].set_title(f"{name} example: episode {int(r.ep_no):02d}", fontsize=10, color=color, pad=14)
        axes[2, c].set_xlabel("time (s)")
    fig.suptitle("Where the features are measured (grey = transport window: grasp_done to t_r)", fontsize=10.5)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Strict5 (김세민 구간 분할 기반)
PHASE_COLORS = {"approach": "#4C78A8", "grasp": "#F58518", "lift": "#54A24B", "carry_right": "#B279A2",
                "place": "#E45756", "retreat": "#72B7B2", "other": "#9E9E9E"}


def is_strict5(names):
    from features import strict5
    return bool(names) and all(n in strict5.FEATURES for n in names)


def _phase_bands(ax, t, phases):
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            ax.axvspan(t[start], t[min(i, len(t) - 1)], color=PHASE_COLORS.get(phases[start], "#9E9E9E"), alpha=0.13, lw=0)
            start = i


def strict5_timeline(dev, cfg, plt):
    """대표 성공·실패 1개씩: 구간 띠 위에 Strict5 다섯 특징이 재는 신호를 그린다.
    대표 = 첫 특징 값이 클래스 중앙값에 가장 가까운 에피소드."""
    from matplotlib.patches import Patch

    from features import strict5
    picks = _pick(dev, cfg["feature_names"][0])
    ds = resolve_dataset(cfg)
    fig, axes = plt.subplots(5, 2, figsize=(11, 11), sharex="col")
    for c, lab in enumerate((1, 0)):
        r = picks[lab]
        ep = load_episode(ds["data_root"] / r.episode_id, lab, arm=ds["arm"])
        k = strict5.kinematics({**ep, "chain": load_chain(arm=ep["arm"])})
        t, ph, cl = k["t"] - k["t"][0], k["phases"], k["closure"]
        color = SUCC if lab == 1 else FAIL
        rel = strict5.release_index(cl)
        track = (np.linalg.norm(ep["action"][:, ARM_SL] - ep["state"][:, ARM_SL], axis=1)
                 if ep["action"] is not None else np.full(len(t), np.nan))
        fstd = np.std(np.abs(k["hand"][:, :4]), axis=1)
        wmag = np.linalg.norm(strict5.angular_velocity(k["R"], k["t"]), axis=1)
        vals = {n: float(r[n]) for n in strict5.FEATURES if n in r}
        rows = [(cl, "hand closure (rad)"), (track, "|action - state| arm (rad)"),
                (fstd, "finger angle std (rad)"), (k["v_p"][:, 1], "palm y-velocity (m/s)" + (", mirrored" if k["mirrored"] else "")),
                (wmag, "palm angular speed (rad/s)")]
        for i, (y, yl) in enumerate(rows):
            ax = axes[i, c]
            _phase_bands(ax, t, ph)
            ax.plot(t, y, color=color, lw=1.6)
            ax.axvline(t[rel], color=INK, lw=1, ls="--")
            ax.set_ylabel(yl, fontsize=8)
            ax.tick_params(labelsize=7)
        m_ap, m_gl, m_lf, m_cr = (ph == "approach"), (ph == "grasp") | (ph == "lift"), ph == "lift", ph == "carry_right"
        win = slice(rel, min(len(t), rel + strict5.post_release_frames(k["fps"])))
        notes = [(1, m_ap, track, "approach_track_err_std"), (2, m_gl, fstd, "novel_finger_sync_at_grasplift_mean"),
                 (3, m_cr, k["v_p"][:, 1], "carry_right_vy_mean")]
        for i, m, y, n in notes:
            if m.any():
                axes[i, c].plot(t[m], y[m], color=INK, lw=2.2)
            axes[i, c].text(0.01, 0.95, f"{n} = {vals.get(n, np.nan):.4g}", transform=axes[i, c].transAxes,
                            fontsize=7.5, va="top", color=INK)
        if m_lf.sum() >= strict5.frames("lift_min", k["fps"]):
            x = np.arange(m_lf.sum()) * (strict5.NOMINAL_FPS / k["fps"])
            a, b = np.polyfit(x, cl[m_lf], 1)
            axes[0, c].plot(t[m_lf], a * x + b, color=INK, lw=2.2)
        axes[0, c].text(0.01, 0.95, f"novel_lift_closure_slope = {vals.get('novel_lift_closure_slope', np.nan):.4g} rad/(1/30 s)",
                        transform=axes[0, c].transAxes, fontsize=7.5, va="top", color=INK)
        axes[4, c].plot(t[win], wmag[win], color=INK, lw=2.4)
        axes[4, c].text(0.01, 0.95, f"novel_post_release_omega_max = {vals.get('novel_post_release_omega_max', np.nan):.4g} (post)",
                        transform=axes[4, c].transAxes, fontsize=7.5, va="top", color=INK)
        axes[0, c].set_title(f"{'Success' if lab == 1 else 'Failure'} example: episode {int(r.ep_no):02d}",
                             fontsize=10, color=color)
        axes[4, c].set_xlabel("time (s)")
    fig.legend(handles=[Patch(color=v, alpha=0.35, label=p) for p, v in PHASE_COLORS.items() if p != "other"]
               + [plt.Line2D([], [], color=INK, ls="--", label="release_i")],
               loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle("Where the Strict5 features are measured (bands = phase segmentation; black = window used by each feature)",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
