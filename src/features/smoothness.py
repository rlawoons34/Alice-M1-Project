"""움직임 매끄러움 지표 2개. 둘 다 '속력' 시계열에 쓴다(Melendez-Calderon 외 2021: 속도에 적용할 때만 유효).
식은 1저자 공개 참조 코드(github.com/siva82kb/SPARC, scripts/smoothness.py)와 같다. 차이: SPARC 최대 차단주파수 fc 기본값을
10 Hz → 3 Hz로 바꿨다(sim 나이퀴스트 4.65 Hz보다 낮게, real·sim에 같은 값. 보고서 카드 8).
둘 다 0에 가까울수록(덜 음수일수록) 매끄럽다. 짧은 창(< 2 s)에서는 믿기 어렵다(보고서 카드 8·9)."""
import numpy as np


def sparc(speed, fs, padlevel=4, fc=3.0, amp_th=0.05):
    """스펙트럼 호 길이(SPARC). speed (T,) ≥ 0, fs = 샘플 주기[Hz]."""
    x = np.asarray(speed, float)
    nfft = int(2 ** (np.ceil(np.log2(len(x))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mf = np.abs(np.fft.fft(x, nfft))
    mf = mf / mf.max()
    sel = f <= fc
    f_sel, m_sel = f[sel], mf[sel]
    above = np.nonzero(m_sel >= amp_th)[0]          # 진폭이 amp_th 이상인 마지막 주파수까지(적응 차단)
    f_sel, m_sel = f_sel[above[0]:above[-1] + 1], m_sel[above[0]:above[-1] + 1]
    if len(f_sel) < 2:
        return np.nan
    return float(-np.sum(np.sqrt((np.diff(f_sel) / (f_sel[-1] - f_sel[0])) ** 2 + np.diff(m_sel) ** 2)))


def ldlj_v(speed, fs):
    """속도 기반 로그 무차원 jerk(LDLJ-V) = −ln( D³ / v_peak² · ∫ (d²v/dt²)² dt )."""
    v = np.asarray(speed, float)
    dt = 1.0 / fs
    dur = len(v) * dt
    jerk = np.diff(v, 2) / dt ** 2
    peak = np.max(np.abs(v))
    if peak <= 0 or len(jerk) == 0:
        return np.nan
    return float(-np.log(dur ** 3 / peak ** 2 * np.sum(jerk ** 2) * dt))
