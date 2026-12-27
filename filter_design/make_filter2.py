#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter design for windowed-sinc resampler, spline-based weight function.

This module is a full analogue of make_filter.py but uses the exact
double-precision weight function from make_filter_next.py as a reference,
then replaces it by a cubic-spline interpolation on a uniform grid
x >= 0 (as in approx_weight.py). The resulting weight function is
w_spline(x) = spline(abs(x)), and it is used for impulse-response
generation and filter measurement.

Spline representation
---------------------
The spline is built in NODE UNITS, exactly as evaluated by the C code
(yars_f32_weight_ver2 in yars.h):

    u = |x| * npu
    j = floor(u)                       # interval index
    t = u - j                          # local coordinate in [0, 1)
    w = a_fit[j] + t*(b_fit[j] + t*(c_fit[j] + t*d_fit[j]))

The node grid is uniform: 0, 1, ..., n_intervals (node units), so no
explicit `nodes` array is needed (neither in Python nor in C).

Legacy-compatible API:
    config, stop_atten, stop_start, minus3db, f_scaled, m = make_filter(...)

The returned `config` has the legacy keys:
    {'fudge', 'window', 'ntaps'}
plus the spline extension keys:
    'npu'         : int, spline nodes per unit (density of the node grid)
    'a_fit'       : float64 ndarray, per-interval constant coefficients
    'b_fit'       : float64 ndarray, per-interval linear coefficients
    'c_fit'       : float64 ndarray, per-interval quadratic coefficients
    'd_fit'       : float64 ndarray, per-interval cubic coefficients
    'half_width'  : int, right edge of the window in x units
    'n_intervals' : int, number of intervals (= len(a_fit))
    'spline_max_err' : float, max |spline - exact| on the query grid
    'minus3db', 'stop_start', 'stop_atten' : filter response params

All internal computations use np.float64.
"""
import os

import numpy as np
from scipy.special import i0
from scipy.fft import fft
import matplotlib.pyplot as plt
from spline_approx import SplineWLS, SplineLS

SPEC_LEN = 1000000

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _compute_N_wf(taps, oversample):
    """
    Compute the tap-grid length N and the window factor wf.

    Matches generate_filter() from the legacy module:
        odd taps : N = (taps-1)*oversample + 1
        even taps: N =  taps   *oversample + 1
        wf = 2*oversample / N

    Returns (N, wf).
    """
    if taps % 2 == 0:
        N = int(taps * oversample + 1)
    else:
        N = int((taps - 1) * oversample + 1)
    wf = 2.0 * oversample / N
    return N, wf


# ---------------------------------------------------------------------------
# Weight function factory
# ---------------------------------------------------------------------------
def _make_weight_fn(taps, attenuation, oversample, fudge, N, wf):
    """
    Build the exact double-precision weight function for given parameters.

    The weight matches the legacy design formula:
        w(x) = sinc(x * fudge) * Kaiser(x * wf)
    where:
        x   is the phase in input-sample units,
        wf  = 2*oversample/N is the legacy window factor,
        Kaiser(u) = I0(beta*sqrt(1-u^2))/I0(beta) for |u| <= 1, 0 otherwise,
        beta = (attenuation + 0.5) / 10.

    Returns a callable w(x) -> np.float64 array (same shape as x).
    """
    beta = (attenuation + 0.5) / 10.0
    I0b = i0(beta)
    fudge = float(fudge)
    wf = float(wf)

    def weight(x):
        x = np.asarray(x, dtype=np.float64)
        # sinc kernel: same argument as legacy yarspy.sinc(m*fudge/oversample)
        s = np.sinc(x * fudge)
        # Kaiser window on u = x*wf, u in [-1, 1]
        u = x * wf
        inside = np.abs(u) <= 1.0
        win = np.zeros_like(u)
        arg = beta * np.sqrt(np.clip(1.0 - u[inside] ** 2, 0.0, None))
        win[inside] = i0(arg) / I0b
        return s * win

    return weight

# ---------------------------------------------------------------------------
# Frequency-response measurement
# ---------------------------------------------------------------------------
def _measure_filter(f, atten):
    """
    Measure the frequency response of an impulse response.

    Identical logic to the legacy measure_filter: FFT with zero-padding to
    SPEC_LEN, find the first local minimum below -0.8*atten (start of
    stop-band), then the max attenuation in the stop-band, then interpolate
    the stop-band start and the -3 dB point.

    Returns:
        stop_atten      : achieved stop-band attenuation (dB)
        stop_band_start : normalised frequency (0..0.5) where stop-band begins
        minus_3db       : normalised -3 dB frequency
    """
    padded = np.zeros(SPEC_LEN, dtype=np.complex128)
    padded[:len(f)] = f
    spec = fft(padded)
    spec = 20.0 * np.log10(np.abs(spec[:SPEC_LEN // 2]) + 1e-15)

    # First local minimum below -0.8*atten
    first_null = 0
    for k in range(1, len(spec) - 1):
        if (spec[k] < -0.8 * atten and
                spec[k - 1] > spec[k] and
                spec[k] < spec[k + 1]):
            first_null = k
            break

    stop_atten = float(np.max(spec[first_null:]))

    # Crossing of the stop-band attenuation level in the transition band
    atten_start = 0
    for k in range(first_null):
        if spec[k] > stop_atten and spec[k + 1] < stop_atten:
            atten_start = k
            break

    stop_band_start = (atten_start +
                       (stop_atten - spec[atten_start]) /
                       (spec[atten_start + 1] - spec[atten_start]))
    stop_band_start /= SPEC_LEN

    # -3 dB point
    minus_3db = 0
    for k in range(first_null):
        if spec[k] > -3.0 and spec[k + 1] < -3.0:
            minus_3db = k
            break

    minus_3db_interp = (minus_3db +
                        (-3.0 - spec[minus_3db]) /
                        (spec[minus_3db + 1] - spec[minus_3db]))
    minus_3db_interp /= SPEC_LEN

    return stop_atten, float(stop_band_start), float(minus_3db_interp)


# ---------------------------------------------------------------------------
# Spline construction on x >= 0 (node units, like the C side)
# ---------------------------------------------------------------------------
def _build_spline_weight(w_exact, half_width, npu, oversample,
                         fitter_cls=SplineWLS,
                         fitter_kwargs=None):
    """
    Build a cubic-spline approximation of the exact weight w_exact(x)
    on x in [0, N], N = floor(half_width).

    The spline is fit in NODE UNITS (u = x * npu), on the uniform node
    grid 0, 1, ..., N*npu, so that the resulting coefficients are directly
    usable by yars_f32_weight_ver2 in yars.h:

        u = |x| * npu
        j = floor(u)
        t = u - j
        w = a_fit[j] + t*(b_fit[j] + t*(c_fit[j] + t*d_fit[j]))

    The weight is even, so only x >= 0 is fit.

    Args:
        w_exact       : callable, exact weight function w(x) (float64)
        half_width    : float, right edge of the window (1/wf)
        npu           : int, spline nodes per unit (NODES_PER_UNIT analogue)
        oversample    : int, M_QUERY (= LP/LS query density)
        fitter_cls    : spline approximator class (SplineWLS / SplineLS)
        fitter_kwargs : kwargs for fitter_cls constructor

    Returns:
        dict with keys:
            'npu'        : int, nodes per unit
            'a_fit'..'d_fit' : float64 ndarray, per-interval coefficients
                               (node units)
            'weights'    : float64 ndarray, raw basis weights (n+2,)
            'max_err'    : float, max |spline - exact| on the query grid
            'n_intervals': int, number of intervals (= len(a_fit))
            'N'          : int, floor(half_width)
    """
    npu = int(npu)
    if npu < 1:
        raise ValueError("npu must be >= 1")

    N = int(np.floor(half_width))
    if N < 1:
        raise ValueError("half_width < 1: cannot build a spline grid")

    # Uniform node grid in NODE UNITS: 0, 1, ..., N*npu
    n_nodes = N * npu
    nodes = np.arange(n_nodes + 1, dtype=np.float64)

    # LP/LS query grid: M_QUERY = oversample subintervals per unit (x units)
    M_QUERY = int(oversample)
    if M_QUERY <= npu:
        raise ValueError(
            f"M_QUERY ({M_QUERY}) must be > npu ({npu})")
    n_seg = N * M_QUERY
    x_query = np.linspace(0.0, float(N), n_seg + 1, dtype=np.float64)

    # Query abscissae in NODE UNITS for the fit
    u_query = x_query * float(npu)

    y_query = w_exact(x_query)

    if fitter_kwargs is None:
        fitter_kwargs = {}
    ap = fitter_cls(nodes, **fitter_kwargs)
    ap.fit(u_query, y_query)

    # Diagnostic error on the query grid (already the fit criterion,
    # but recompute for LS to get max |err| rather than rms).
    y_hat_q = ap.predict(u_query)
    max_err = float(np.max(np.abs(y_hat_q - y_query)))

    return {
        'npu':         int(npu),
        'a_fit':       ap.a_fit.copy(),
        'b_fit':       ap.b_fit.copy(),
        'c_fit':       ap.c_fit.copy(),
        'd_fit':       ap.d_fit.copy(),
        'weights':     ap.weights.copy(),
        'max_err':     max_err,
        'n_intervals': int(len(ap.a_fit)),
        'N':           int(N),
    }


# ---------------------------------------------------------------------------
# Weight function factory: spline-based, evaluated at abs(x)
# ---------------------------------------------------------------------------
def _make_spline_weight_fn(spline):
    """
    Build a callable w_spline(x) = spline value at |x|, evaluated exactly
    like yars_f32_weight_ver2 in yars.h (node units, j = floor(u),
    t = u - j).

    The spline domain is [0, n_intervals] in node units. Outside it the
    spline clamps to the last interval (same as the C code, where i is
    clamped/zeroed — note the C code returns 0 for i >= nseg; here we
    clamp, which is fine for |x| beyond half_width where the exact
    Kaiser window is already ~0).
    """
    a_fit = spline['a_fit']
    b_fit = spline['b_fit']
    c_fit = spline['c_fit']
    d_fit = spline['d_fit']
    npu   = spline['npu']
    n_int = len(a_fit)

    def w_spline(x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x)
        u = ax * float(npu)
        j = np.floor(u).astype(np.int64)
        j = np.clip(j, 0, n_int - 1)
        t = u - j
        return (a_fit[j] + t * (b_fit[j] + t * (c_fit[j] + t * d_fit[j])))

    return w_spline


# ---------------------------------------------------------------------------
# Impulse-response generation using the spline weight
# ---------------------------------------------------------------------------
def _generate_impulse_response_spline(taps, oversample, w_spline):
    """
    Sample w_spline on the tap grid and normalise to unit sum.
    Mirrors _generate_impulse_response from make_filter_next.py.
    """
    N, wf = _compute_N_wf(taps, oversample)
    m = np.arange(-(N - 1) / 2, (N - 1) / 2 + 1, 1.0, dtype=np.float64)
    x = m / oversample
    f = w_spline(x)
    s = np.sum(f)
    if s == 0.0:
        raise ValueError("sum of impulse response is zero; check fudge/spline")
    f = f / s
    return f, x, wf


# ---------------------------------------------------------------------------
# Main design routine (legacy-compatible signature + npu)
# ---------------------------------------------------------------------------
def make_filter(taps, attenuation, oversample=1000, npu=8,
                fitter='wls', verbose=True):
    """
    Design a windowed-sinc low-pass filter using a cubic-spline weight.

    Full analogue of make_filter.py: same return tuple, same legacy config
    keys, but the weight function is a spline approximation of the exact
    double-precision Kaiser-windowed sinc. The spline is built in NODE
    UNITS, exactly as evaluated by the C code (yars_f32_weight_ver2).

    Args:
        taps        : number of filter taps (odd; even is rounded up)
        attenuation : desired stop-band attenuation (dB)
        oversample  : oversampling used for the tap grid (default 1000)
                      also used as M_QUERY for the spline fit
        npu         : spline nodes per unit (NODES_PER_UNIT analogue)
        fitter      : 'wls' (SplineWLS, default) or 'ls' (SplineLS)
        verbose     : print binary-search trace and final statistics

    Returns:
        config      : dict with legacy keys + spline arrays:
                        'fudge', 'window', 'ntaps',
                        'npu', 'a_fit', 'b_fit', 'c_fit', 'd_fit',
                        'half_width', 'n_intervals', 'spline_max_err',
                        'minus3db', 'stop_start', 'stop_atten'
                      (no 'nodes'/'h_node': the node grid is uniform,
                      j = floor(u), t = u - j)
        stop_atten  : achieved stop-band attenuation (dB)
        stop_start  : normalised stop-band start frequency
        minus3db    : normalised -3 dB frequency
        f_scaled    : scaled impulse response (f * oversample)
        m           : index array m / oversample
    """
    taps = int(taps)
    if taps % 2 == 0:
        taps += 1
    oversample = int(oversample)
    npu = int(npu)
    target = 0.5 / oversample

    if fitter == 'wls':
        fitter_cls = SplineWLS
        fitter_kwargs = {}
    elif fitter == 'ls':
        fitter_cls = SplineLS
        fitter_kwargs = {}
    else:
        raise ValueError(f"unknown fitter: {fitter}")

    N, wf = _compute_N_wf(taps, oversample)
    half_width = 1.0 / wf

    def build(fudge_val):
        """Build exact weight, spline, impulse, measure."""
        wfn_exact = _make_weight_fn(
            taps, attenuation, oversample, fudge_val, N, wf)

        spline = _build_spline_weight(
            wfn_exact, half_width, npu, oversample,
            fitter_cls=fitter_cls, fitter_kwargs=fitter_kwargs)

        wfn_spline = _make_spline_weight_fn(spline)
        f, x, _ = _generate_impulse_response_spline(
            taps, oversample, wfn_spline)
        sa, ss, m3 = _measure_filter(f, attenuation)

        return {
            'fudge': fudge_val,
            'w_exact': wfn_exact,
            'spline': spline,
            'w_spline': wfn_spline,
            'f': f,
            'x': x,
            'stop_atten': sa,
            'stop_start': ss,
            'minus3db': m3,
        }

    # --- Binary search on fudge (same bracketing as legacy) ---------------
    fudge1 = 1.0
    b1 = build(fudge1)

    fudge2 = 0.75
    b2 = build(fudge2)

    if verbose:
        print(f"    fudge: {fudge1:.10f}   stop_band_start: "
              f"{b1['stop_start']:.10f}   1")
        print(f"    fudge: {fudge2:.10f}   stop_band_start: "
              f"{b2['stop_start']:.10f}   2")

    # Initialise final state
    best = b1
    fudge = fudge1
    ss1 = b1['stop_start']
    ss2 = b2['stop_start']

    while (ss1 - ss2) > 1e-10:
        fudge = (fudge1 + fudge2) / 2.0
        cur = build(fudge)

        if ss1 < ss2:
            if verbose:
                print("stop_band_start1 < stop_band_start2 during iteration")
            break

        if (np.abs(fudge2 - fudge1) / 2.0) < (
                fudge * 2.0 * np.finfo(float).eps):
            if verbose:
                print("No changes in fudge")
            break

        if cur['stop_start'] > 1.0:
            raise ValueError(
                f"    Fail: {fudge1:.10f}   {fudge:.10f}   {fudge2:.10f}")

        if cur['stop_start'] <= target:
            fudge2 = fudge
            ss2 = cur['stop_start']
            choice = 2
        else:
            fudge1 = fudge
            ss1 = cur['stop_start']
            choice = 1

        best = cur
        if verbose:
            print(f"    fudge: {fudge:.10f}   stop_band_start: "
                  f"{cur['stop_start']:.10f}   {choice}  "
                  f"delta: {ss1 - ss2:.3e}")

    # --- Final spline & weight with the tuned fudge -----------------------
    final = build(fudge)
    spline = final['spline']
    w_spline = final['w_spline']
    f = final['f']
    x = final['x']
    stop_atten = final['stop_atten']
    stop_start = final['stop_start']
    minus3db = final['minus3db']

    # --- Legacy-compatible config ----------------------------------------
    config = {
        # legacy keys
        'fudge':  float(fudge),
        'window': float(wf),
        'ntaps':  int(taps),

        # Filter freq response params
        'minus3db': oversample * minus3db * 2.0,
        'stop_start': oversample * stop_start * 2.0,
        'stop_atten': stop_atten,

        # spline extension keys (node units, as in C)
        'npu':         int(npu),
        'a_fit':       spline['a_fit'].astype(np.float64),
        'b_fit':       spline['b_fit'].astype(np.float64),
        'c_fit':       spline['c_fit'].astype(np.float64),
        'd_fit':       spline['d_fit'].astype(np.float64),
        'half_width':  int(half_width),
        'n_intervals': int(spline['n_intervals']),
        'spline_max_err': float(spline['max_err']),
    }

    if verbose:
        print(f"\n# make_filter({taps}, {attenuation}, "
              f"oversample={oversample}, npu={npu}, fitter='{fitter}')")
        print(f"#   Pass band width  : {stop_start * oversample * 2:.10f} "
              f"(should be 1.0)")
        print(f"#   Stop band atten. : {abs(stop_atten):.2f} dB")
        print(f"#   -3dB band width  : {oversample * minus3db / 0.5:.3f}")
        print(f"#   length           : {taps}")
        print(f"#   Fudge            : {fudge:.10e}")
        print(f"#   Window factor    : {wf:.10e}")
        print(f"#   npu              : {npu}")
        print(f"#   intervals        : {spline['n_intervals']}")
        print(f"#   spline max err   : {spline['max_err']:.6e}")

    f_scaled = f * oversample
    m_norm = x  # x is already m/oversample

    return config, stop_atten, stop_start, minus3db, f_scaled, m_norm


# ---------------------------------------------------------------------------
# Plotting (analogue of plot_filter.py)
# ---------------------------------------------------------------------------
def plot_filter(f, atten, stop_band_start, minus3db, target,
                filename=None, title_suffix=""):
    """
    Plot the frequency response of a filter (same as plot_filter.py,
    but with an optional title suffix so legacy vs spline plots can be
    distinguished).
    """
    padded = np.zeros(SPEC_LEN, dtype=np.complex128)
    padded[:len(f)] = f
    spec = fft(padded)
    spec_db = 20.0 * np.log10(np.abs(spec[:SPEC_LEN // 2]) + 1e-15)
    freq = np.linspace(0, 0.5, SPEC_LEN // 2)

    target *= 2.0
    freq_norm = freq / target

    print("\n# Frequency response:")
    current = 0.025
    for i, f_val in enumerate(freq_norm):
        if f_val >= current:
            print(f"#   freq = {2.0 * f_val:.3f}, "
                  f"level = {spec_db[i]:.2f}")
            current += 0.025
            if current > 0.6:
                break

    stop_band_start_norm = stop_band_start / target
    minus3db_norm = minus3db / target

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(freq_norm, spec_db, label='Frequency response')
    ax.axvline(x=stop_band_start_norm, color='r', linestyle='--',
               label='Stop-band start')
    ax.axvline(x=minus3db_norm, color='g', linestyle='--',
               label='-3 dB point')
    ax.axhline(y=-3, color='g', linestyle=':', alpha=0.5)
    ax.axhline(y=-atten, color='r', linestyle=':', alpha=0.5,
               label=f'Target attenuation {atten} dB')
    ax.axvspan(stop_band_start_norm, 1, alpha=0.2, color='grey',
               label='Stop-band')
    ax.set_xlabel('Normalised frequency (relative to 1/oversample)')
    ax.set_ylabel('Amplitude (dB)')
    title = 'Filter frequency response'
    if title_suffix:
        title += f' ({title_suffix})'
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    ax.set_xlim(0, 0.6)

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")
        return None
    else:
        return fig


def plot_weight_comparison(w_exact, w_spline, half_width, n_points=8001,
                           filename=None, title_suffix=""):
    """
    Plot exact vs spline weight functions on x >= 0, and their difference.
    """
    x = np.linspace(0.0, half_width, n_points)
    ye = w_exact(x)
    ys = w_spline(x)
    err = ys - ye

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax = axes[0]
    ax.plot(x, ye, 'k-', lw=1.2, label='w(x) exact')
    ax.plot(x, ys, 'r--', lw=1.0, label='w_spline(x)')
    ax.axvline(half_width, color='g', ls=':', lw=0.8,
               label='half_width')
    ax.set_ylabel('w(x)')
    title = 'Weight approximation'
    if title_suffix:
        title += f' ({title_suffix})'
    ax.set_title(title)
    ax.grid(True)
    ax.legend()

    ax = axes[1]
    ax.plot(x, err, 'b-', lw=1.0)
    ax.axhline(0, color='k', lw=0.5)
    ax.axhline(np.max(np.abs(err)), color='r', ls=':', lw=0.8)
    ax.axhline(-np.max(np.abs(err)), color='r', ls=':', lw=0.8)
    ax.set_xlabel('x (input-sample units, x >= 0)')
    ax.set_ylabel('error')
    ax.set_title(f'max|error| = {np.max(np.abs(err)):.3e}')
    ax.grid(True)

    plt.tight_layout()
    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")
        return None
    else:
        return fig


def write_filter_c(config, filename=None, name_prefix="yars_f32",
                   f_scaled=None, m=None, precision=10,
                   header_comment=True):
    """
    Write the filter configuration to a C source file compatible with
    yarsCfgF32StVer2 from yars.h.

    Generates:
      - YARS_CONST yarsSplineSegF32St <prefix>_seg[]      (AoS, nseg elements)
      - YARS_CONST yarsCfgF32StVer2  <prefix>_cfg   (initializer)

    The coefficients a_fit..d_fit are already in NODE UNITS (same convention
    as yars_f32_weight_ver2), so they are emitted as-is.

    Args:
        config        : dict returned by make_filter()
        filename      : output path. If None, defaults to
                        '<prefix>_config.c' next to this script.
                        If a file-like object (has .write), writes to it.
        name_prefix   : base name for the generated symbols.
                        Default 'yars_f32' -> yars_f32_seg, yars_f32_cfg.
                        Use e.g. 'yars_f32_79tap_npu8' to emit several
                        configs into one project without name clashes.
        f_scaled, m   : optional impulse-response data (unused in the
                        config itself; kept for API compatibility).
        precision     : number of significant digits for float literals.
        header_comment: emit the leading comment block with parameters.

    Returns:
        The absolute path of the written file (or the file-like object
        passed in).

    Notes:
        - All float literals carry the 'f' suffix (no double->float
          narrowing).
        - 'nodes' is NOT emitted: the spline grid is uniform, so the C
          side computes the interval index and local coordinate from x.
        - 'fudge' / 'window' are NOT part of the C config: they are
          already baked into the spline coefficients at generation time.
    """
    nseg = int(config['n_intervals'])
    assert nseg > 0, "empty spline"
    assert nseg <= 0xFFFFFFFF, "nseg overflows uint32_t"
    assert 1 <= int(config['npu']) <= 255, "npu out of uint8_t range"
    assert int(config['ntaps']) <= 0xFFFF, "ntaps out of uint16_t range"

    # --- Sanitize name_prefix into a valid C identifier -------------------
    if not name_prefix or not name_prefix.isidentifier():
        raise ValueError(
            f"name_prefix must be a valid C identifier, got: {name_prefix!r}")
    if name_prefix[0].isdigit():
        raise ValueError(
            f"name_prefix must not start with a digit: {name_prefix!r}")

    seg_name      = f"{name_prefix}_seg"
    defaults_name = f"{name_prefix}_cfg"

    a_fit = config['a_fit']
    b_fit = config['b_fit']
    c_fit = config['c_fit']
    d_fit = config['d_fit']
    assert (len(a_fit) == len(b_fit) == len(c_fit) == len(d_fit) == nseg), \
        "spline array lengths disagree with n_intervals"

    # --- Resolve output target ---------------------------------------------
    close_after = False
    if filename is None:
        filename = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f'{name_prefix}_config.c')
        close_after = True
        out = open(filename, 'w', encoding='utf-8')
    elif hasattr(filename, 'write'):
        out = filename
    else:
        close_after = True
        out = open(filename, 'w', encoding='utf-8')

    try:
        # --- Header comment ------------------------------------------------
        if header_comment:
            out.write("/* ============================================================\n")
            out.write(" * Generated by make_filter2.py -- do not edit by hand.\n")
            out.write(f" * config: {name_prefix}\n")
            out.write(f" * ntaps={config['ntaps']}  npu={config['npu']}  nseg={nseg}\n")
            out.write(f" * fudge={config['fudge']:.{precision}e}  "
                      f"window={config['window']:.{precision}e}\n")
            out.write(f" * half_width={config['half_width']:.6f}  "
                      f"spline_max_err={config['spline_max_err']:.3e}\n")
            out.write(" * ============================================================ */\n\n")

        out.write("#include \"yars.h\"\n\n")

        # --- AoS segments --------------------------------------------------
        out.write(f"YARS_CONST yarsSplineSegF32St {seg_name}[] = {{\n")
        for i in range(nseg):
            out.write(
                f"    {{ {a_fit[i]:.{precision}e}f, "
                f"{b_fit[i]:.{precision}e}f, "
                f"{c_fit[i]:.{precision}e}f, "
                f"{d_fit[i]:.{precision}e}f }},"
                f"   /* {i} */\n")
        out.write("};\n\n")

        # --- Config initializer --------------------------------------------
        out.write(f"YARS_CONST yarsCfgF32StVer2 {defaults_name} = {{\n")
        out.write(f"    .seg   = {seg_name},\n")
        out.write(f"    .nseg  = {nseg}u,\n")
        out.write(f"    .ntaps = {int(config['ntaps'])}u,\n")
        out.write(f"    .npu   = {int(config['npu'])}u,\n")
        out.write("};\n")

    finally:
        if close_after:
            out.close()

    # --- Report ------------------------------------------------------------
    if close_after:
        path = os.path.abspath(filename)
        print(f"# C config written to: {path}")
        print(f"#   name={name_prefix}  nseg={nseg}  "
              f"ntaps={config['ntaps']}  npu={config['npu']}")
        return path

    return out


# ---------------------------------------------------------------------------
# Self-test / demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    taps = 79
    attenuation = 100.0
    oversample = 2000
    npu = 16

    config, stop_atten, stop_start, minus3db, f_scaled, m = make_filter(
        taps, attenuation, oversample=oversample, npu=npu,
        fitter='wls', verbose=True)

    print("\n# config keys:", list(config.keys()))
    print(f"# spline max err: {config['spline_max_err']:.6e}")

    # Reconstruct the exact and spline weights for comparison
    N, wf = _compute_N_wf(taps, oversample)
    half_width = 1.0 / wf
    w_exact = _make_weight_fn(taps, attenuation, oversample,
                              config['fudge'], N, wf)

    # Build the spline weight from config (same logic as _make_spline_weight_fn)
    spline_view = {
        'a_fit': config['a_fit'],
        'b_fit': config['b_fit'],
        'c_fit': config['c_fit'],
        'd_fit': config['d_fit'],
        'npu':   config['npu'],
    }
    w_spline = _make_spline_weight_fn(spline_view)

    # Plot both views
    target = 0.5 / oversample
    fig1 = plot_weight_comparison(
        w_exact, w_spline, half_width,
        title_suffix=f'npu={npu}, oversample={oversample}')
    fig2 = plot_filter(
        f_scaled / oversample, attenuation, stop_start, minus3db, target,
        title_suffix=f'spline weight, npu={npu}')

    plt.show()
