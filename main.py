"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.

Method (all robust / median based, log space):
  1. Floor filter: inactive periods log very low "floor" readings.  A reading
     is floor when it is far below its local level (isolated dips, wide
     window) or absolutely tiny and far below the active level.
  2. Glitch filter: isolated readings far above the local level are ignored
     for level estimation (they still count as active readings).
  3. Rules A / B for insufficient_data (too few active readings, or the
     active span is under 14 days).
  4. Change detection on a rolling-median smoothed log level: first
     sustained departure from the early baseline, refined by a jump-only
     change-point fit over a fixed window (a line post-model is too
     flexible and lets an early kink fit a step as a slow ramp); for a
     gradual rise the onset is refined again by the change-point gain
     (SSE reduction of a kink model vs a single constant).
  5. Shape classification from the post-onset level: still rising at the end
     (sustained_rise), flat plateau (step_stable), or peak then recovery
     toward the old baseline (spike_recovery).
  6. Rule C: a departure confined to the last 2-5 elevated readings with
     under 7 days from the departure midpoint to the end is
     insufficient_data.
"""

import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def roll_median(vals, win):
    """Centred rolling median with an odd window, shrinking at the edges."""
    n = len(vals)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    logv = [math.log(max(x, 1e-12)) for x in v]

    # ---- 1. floor filter -----------------------------------------------
    # pass 1: isolated dips far below the local level (wide window, since
    # floor readings can be a third of the series in stretches)
    win = 15 if n >= 15 else (n if n % 2 else n - 1)
    if win < 3:
        win = 3
    loc = roll_median(logv, win)
    floor = [False] * n
    for i in range(n):
        if logv[i] < loc[i] - math.log(3.0):
            floor[i] = True
    # pass 2: absolutely tiny readings far below the active level.  The
    # generator logs inactive-floor readings around 0.02-0.2 whatever the
    # baseline; guard with the active level so a genuinely tiny baseline
    # is not wiped out.
    hi_vals = [x for x in v if x > 0.25]
    if hi_vals:
        hi_med = median(hi_vals)
        for i in range(n):
            if not floor[i] and v[i] < 0.25 and v[i] < 0.35 * hi_med:
                floor[i] = True

    act_t = [t[i] for i in range(n) if not floor[i]]
    act_v = [v[i] for i in range(n) if not floor[i]]
    act_log = [logv[i] for i in range(n) if not floor[i]]
    na = len(act_t)

    # ---- 2. rules A / B -------------------------------------------------
    if na < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitch filter (for level estimation only) -------------------
    w2 = 7 if na >= 7 else (na if na % 2 else na - 1)
    if w2 < 3:
        w2 = 3
    loc2 = roll_median(act_log, w2)
    glitch = [False] * na
    for i in range(na):
        if act_log[i] > loc2[i] + math.log(2.5):
            glitch[i] = True
    keep_t = [act_t[i] for i in range(na) if not glitch[i]]
    keep_log = [act_log[i] for i in range(na) if not glitch[i]]
    nk = len(keep_t)
    if nk < 10:
        keep_t, keep_log = act_t, act_log
        nk = na

    # smoothed log level on the kept readings
    sm = roll_median(keep_log, 9 if nk >= 9 else (nk if nk % 2 else nk - 1))

    # ---- 4. baseline and departure --------------------------------------
    # baseline from the raw kept values of the first quarter, trimmed of
    # restart transients (median is robust, but a transient at the very
    # start still lifts it a little)
    kq = max(5, nk // 4)
    early = keep_log[: max(10, nk // 4)]
    emed = median(early)
    mad = median([abs(x - emed) for x in early]) or 0.05
    trim = [x for x in early if abs(x - emed) <= 2.5 * mad]
    base = median(trim) if trim else emed
    mad2 = median([abs(x - base) for x in trim]) if trim else mad
    sigma = max(1.4826 * (mad2 or 0.05), 0.04)

    # departure threshold: clearly above the early baseline
    thr = base + max(0.17, 2.0 * sigma)

    onset_idx = None
    for i in range(nk):
        if sm[i] > thr:
            nxt = sm[i : i + 5]
            if len(nxt) >= 3 and median(nxt) > base + 0.5 * (thr - base):
                onset_idx = i
                break
    if onset_idx is None:
        # no sustained departure: check for a spike that already recovered
        peak = max(sm)
        if peak > base + max(0.35, 3.0 * sigma):
            pk = sm.index(peak)
            j = pk
            while j > 0 and sm[j - 1] > base + 0.12:
                j -= 1
            onset_idx = j
        else:
            return "no_change", None

    # refine onset with a change-point (kink) fit over a FIXED window
    # [onset_idx-30, onset_idx+12]: constant before tau, a jump to a new
    # constant after tau. jump-only on purpose: a line post-model is too
    # flexible and lets an early tau fit a step as a slow ramp. result
    # clamped to within 7 days before the first threshold crossing (the
    # smoothed level lags the true onset by about that much).
    def kink_sse(tau_idx):
        pre = keep_log[L:tau_idx]
        post = keep_log[tau_idx:R]
        if len(pre) < 3 or len(post) < 3:
            return float("inf")
        c0 = median(pre)
        c1 = median(post)
        return sum((x - c0) ** 2 for x in pre) + sum((x - c1) ** 2 for x in post)

    L = max(0, onset_idx - 30)
    R = min(nk, onset_idx + 12)
    lo = max(L + 3, onset_idx - 20)
    hi = min(R - 3, onset_idx + 5)
    best_tau, best_sse = onset_idx, kink_sse(onset_idx)
    for cand in range(lo, hi + 1):
        s = kink_sse(cand)
        if s < best_sse:
            best_sse, best_tau = s, cand

    if best_tau <= 0:
        onset_time = keep_t[0]
    elif best_tau >= nk:
        onset_time = keep_t[-1]
    else:
        onset_time = 0.5 * (keep_t[best_tau - 1] + keep_t[best_tau])
    first_x = keep_t[onset_idx]
    onset_time = min(max(onset_time, first_x - 7.0), first_x)
    onset_time = min(max(onset_time, t[0]), t[-1])

    # confirmation counts (on active readings, glitches included)
    pre_n = sum(1 for x in act_t if x < onset_time)
    post = [(x, y) for x, y in zip(act_t, act_v) if x >= onset_time]
    post_n = len(post)
    pre_span = (onset_time - act_t[0]) if pre_n else 0.0
    post_span = (act_t[-1] - onset_time) if post_n else 0.0

    post_k = [(x, y) for x, y in zip(keep_t, keep_log) if x >= onset_time]
    if len(post_k) < 3:
        post_k = [(x, y) for x, y in zip(keep_t, keep_log) if x >= keep_t[best_tau]]

    # ---- 5. rule C / confirmation ---------------------------------------
    tail_thr = base + max(0.17, 2.0 * sigma)
    tail = [y for (x, y) in post_k if y > tail_thr]
    if post_n < 7 or post_span < 14.0:
        if 2 <= len(tail) <= 5 and post_n <= 5:
            pre_dep = [x for x in act_t if x < onset_time]
            first_tail = min(
                (x for (x, y) in post_k if y > tail_thr), default=None
            )
            if pre_dep and first_tail is not None:
                mid = 0.5 * (pre_dep[-1] + first_tail)
                if act_t[-1] - mid < 7.0:
                    return "insufficient_data", None
        if pre_n < 6 or pre_span < 10.0:
            return "insufficient_data", None
        if post_n <= 5:
            return "insufficient_data", None
        return "no_change", None

    # ---- 6. shape classification -----------------------------------------
    # peak / end / mid from the raw kept values (the smoothed peak
    # understates a short spike, the smoothed end overstates a recovery)
    post_logs_all = [y for (_, y) in post_k]
    if post_logs_all:
        srt = sorted(post_logs_all)
        p90 = srt[min(len(srt) - 1, int(0.9 * len(srt)))]
    else:
        p90 = max(sm)
    peak = max(max(sm[best_tau:]) if best_tau < nk else max(sm), p90)
    tail_n = max(3, nk // 7)
    end_level = median(keep_log[-tail_n:])
    seg = post_logs_all
    mid_level = median(seg[len(seg) // 3 : 2 * len(seg) // 3]) if len(seg) >= 6 else end_level

    elev_peak = peak - base
    elev_end = end_level - base
    if elev_peak <= 0:
        return "no_change", None
    rec = elev_end / elev_peak if elev_peak > 0 else 1.0

    if rec < 0.5 and elev_peak > max(0.30, 2.5 * sigma):
        label = "spike_recovery"
    elif end_level > mid_level + 0.10:
        label = "sustained_rise"
    elif end_level > base + max(0.15, 2.0 * sigma):
        label = "step_stable"
    else:
        return "no_change", None

    # ---- 7. onset refinement for a gradual rise ------------------------
    # the jump-only kink fit is right for steps and spikes, but a gradual
    # rise has no sharp jump: there the change-point gain (SSE reduction
    # of a kink model vs a single constant over [tau-15, tau+25]) locates
    # the true kink. only use it when the shape is a rise.
    if label == "sustained_rise":
        def kink_gain(tau_idx):
            lo_w = max(0, tau_idx - 15)
            hi_w = min(nk, tau_idx + 25)
            if tau_idx - lo_w < 5 or hi_w - tau_idx < 3:
                return -1.0
            win = keep_log[lo_w:hi_w]
            c = median(win)
            sse_const = sum((x - c) ** 2 for x in win)
            pre = keep_log[lo_w:tau_idx]
            post = keep_log[tau_idx:hi_w]
            post_t = keep_t[tau_idx:hi_w]
            c0 = median(pre)
            sse = sum((x - c0) ** 2 for x in pre)
            c1 = median(post)
            sse_jump = sum((x - c1) ** 2 for x in post)
            t0 = keep_t[tau_idx]
            num = sum((x - t0) * (y - c0) for x, y in zip(post_t, post))
            den = sum((x - t0) ** 2 for x in post_t)
            s = num / den if den > 0 else 0.0
            if s < 0:
                s = 0.0
            sse_line = sum(
                (y - (c0 + s * (x - t0))) ** 2 for x, y in zip(post_t, post)
            )
            return sse_const - (sse + min(sse_jump, sse_line))

        glo = max(5, onset_idx - 20)
        ghi = min(nk - 3, onset_idx + 5)
        g_tau, g_best = onset_idx, kink_gain(onset_idx)
        for cand in range(glo, ghi + 1):
            g = kink_gain(cand)
            if g > g_best:
                g_best, g_tau = g, cand
        if g_tau <= 0:
            g_onset = keep_t[0]
        elif g_tau >= nk:
            g_onset = keep_t[-1]
        else:
            g_onset = 0.5 * (keep_t[g_tau - 1] + keep_t[g_tau])
        g_onset = min(max(g_onset, first_x - 7.0), first_x)
        g_onset = min(max(g_onset, t[0]), t[-1])
        # keep the refined onset only if the confirmation still holds
        g_pre_n = sum(1 for x in act_t if x < g_onset)
        g_post = [(x, y) for x, y in zip(act_t, act_v) if x >= g_onset]
        g_pre_span = (g_onset - act_t[0]) if g_pre_n else 0.0
        g_post_span = (act_t[-1] - g_onset) if g_post else 0.0
        if g_pre_n >= 6 and g_pre_span >= 10.0 and len(g_post) >= 7 and g_post_span >= 14.0:
            onset_time = g_onset

    return label, onset_time


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        t = data["timestamps"]
        v = data["values"]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
