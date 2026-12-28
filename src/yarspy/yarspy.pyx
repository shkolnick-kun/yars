# -*- coding: utf-8 -*-
"""
    Copyright 2026 anonimous <shkolnick-kun@gmail.com> and contributors.

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions
    and limitations under the License.
"""

#cython: language_level=3
#distutils: language=c

"""
Cython wrapper for the YARS (Yet Another Resampler) library.

This module provides high-performance sample rate conversion using a windowed
sinc filter. It supports arbitrary output-to-input frequency ratios and
integrates seamlessly with NumPy arrays.

Three precision modes are available:
    - YARS_F32 : 32‑bit floating‑point
    - YARS_I32 : 32‑bit fixed‑point (Q1.30 data, Q8.24 phase)
    - YARS_I16 : 16‑bit fixed‑point (Q1.15 data, Q8.24 phase)

A second‑generation floating‑point API is also provided (spline‑based weight
function, see `yarsCfgF32StVer2` in yars.h):
    - `weight2`       : evaluate spline‑based filter weights
    - `Resampler2`    : spline‑based resampler
    - `print_cfg2`    : emit a C config for the spline‑based resampler

Both `weight2` and `Resampler2` accept `cfg=None`, in which case the default
spline configuration `yars2_f32_def_cfg` (79 taps, npu=16, 100 dB) is used.

Examples:
    >>> import numpy as np
    >>> from yarspy import Resampler, YARS_F32
    >>> def source(resampler):
    ...     return np.sin(2 * np.pi * 440.0 * t)  # example
    >>> res = Resampler(input_cb=source, ratio=2.0, mode=YARS_F32)
    >>> output = res()  # get next resampled sample

    Second‑generation (spline) usage:
    >>> from yarspy import Resampler2, weight2, print_cfg2
    >>> # Default config (79 taps, npu=16, 100 dB):
    >>> w = weight2(x_array)
    >>> res = Resampler2(input_cb=source, ratio=1.5)
    >>> out = res()
    >>> # Or with an explicit spline config:
    >>> from make_filter2 import make_filter
    >>> cfg, *_ = make_filter(79, 100.0, oversample=2000, npu=16,
    ...                       verbose=False)
    >>> w = weight2(x_array, cfg)
    >>> res = Resampler2(input_cb=source, ratio=1.5, cfg=cfg)
    >>> print_cfg2(cfg, name='yars_f32_79tap_npu16')
"""

from libc cimport stdint
from libcpp cimport bool
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset

ctypedef stdint.uint8_t  _uint8_t
ctypedef stdint.uint16_t _uint16_t
ctypedef stdint.uint32_t _uint32_t

ctypedef stdint.int8_t   _int8_t
ctypedef stdint.int16_t  _int16_t
ctypedef stdint.int32_t  _int32_t
ctypedef stdint.int64_t  _int64_t


# ============================================================================
#  Mode constants
# ============================================================================
YARS_F32 = 0
YARS_I32 = 1
YARS_I16 = 2

# ============================================================================
#  C API imports from yars.c
# ============================================================================
cdef extern from "yars.c":

    # Maximum ratio for ring buffer expansion (macro)
    int YARS_MAX_RATIO

    # ---------- f32 ----------
    ctypedef struct yarsStateF32St:
        float *    ring
        float      freq_ratio
        float      phase
        _uint16_t  index

    ctypedef struct yarsCfgF32St:
        float *    poly
        float      fudge
        float      window
        _uint16_t  ntaps
        _uint8_t   npoly

    cdef yarsCfgF32St yars_f32_defaults

    cdef float yars_f32_sinc(float x)
    cdef float yars_f32_even_poly(float *p, _uint8_t n, float x)
    cdef float yars_f32_weight(yarsCfgF32St * cfg, float x)
    cdef float yars_f32_run(yarsCfgF32St * cfg, yarsStateF32St * state,
                            float (*input_cb)(void *), void * cbarg)

    # ---------- f32 ver2 (spline-based weight) ----------
    ctypedef struct yarsSplineSegF32St:
        float a
        float b
        float c
        float d

    ctypedef struct yarsCfgF32StVer2:
        yarsSplineSegF32St * seg
        _uint32_t nseg
        _uint16_t ntaps
        _uint8_t  npu

    cdef float yars_f32_weight_ver2(yarsCfgF32StVer2 * cfg, float x)
    cdef float yars_f32_run_ver2(yarsCfgF32StVer2 * cfg,
                                 yarsStateF32St * state,
                                 float (*input_cb)(void *),
                                 void * cbarg)

    # ---------- i32 ----------
    ctypedef struct yarsStateI32St:
        _int32_t * ring
        _int32_t   freq_ratio
        _int32_t   phase
        _uint16_t  index

    ctypedef struct yarsCfgI32St:
        _int32_t * poly
        _int8_t  * fd_poly
        _int32_t   fudge
        _int32_t   window
        _uint16_t  ntaps
        _uint8_t   npoly
        _int8_t    fd_fudge
        _int8_t    fd_window

    cdef yarsCfgI32St yars_i32_defaults

    cdef _int32_t yars_i32_sinc(_int32_t x24)
    cdef _int32_t yars_i32_weight(yarsCfgI32St * cfg, _int32_t x24)
    cdef _int32_t yars_i32_run(yarsCfgI32St * cfg, yarsStateI32St * state,
                               _int32_t (*input_cb)(void *), void * cbarg)

    # ---------- i16 ----------
    ctypedef struct yarsStateI16St:
        _int16_t * ring
        _int32_t   freq_ratio
        _int32_t   phase
        _uint16_t  index

    ctypedef struct yarsCfgI16St:
        _int16_t * poly
        _int8_t  * fd_poly
        _int32_t   fudge
        _int32_t   window
        _uint16_t  ntaps
        _uint8_t   npoly
        _int8_t    fd_fudge
        _int8_t    fd_window

    cdef yarsCfgI16St yars_i16_defaults

    cdef _int16_t yars_i16_sinc(_int32_t x24)
    cdef _int16_t yars_i16_weight(yarsCfgI16St * cfg, _int32_t x24)
    cdef _int16_t yars_i16_run(yarsCfgI16St * cfg, yarsStateI16St * state,
                               _int16_t (*input_cb)(void *), void * cbarg)


# Default spline config for the second-generation resampler.
# The file is included into the extension TU by Cython.
cdef extern from "yars2_f32_def_cfg.c":
    cdef yarsCfgF32StVer2 yars2_f32_def_cfg


# ============================================================================
import numpy as np
cimport numpy as np
import traceback as tb


# ------------------------------------------------------------------------------
#  Helper functions for configuration handling
# ------------------------------------------------------------------------------

def _compute_fixed_value(float x, int max_bits=32):
    """
    Convert a floating-point number to Q-format with dynamic exponent.

    Args:
        x (float): Value to convert.
        max_bits (int): Maximum number of bits for the integer part
            (32 or 16).  If the scaled value would exceed the representable
            range, the exponent is increased (i.e. the value is scaled down).

    Returns:
        tuple: (integer_value, exponent)
    """
    cdef int fd = 31
    cdef float i = x
    while abs(i) > 0.4999:
        fd -= 1
        i /= 2.0
    # Compute scaled integer
    cdef _int64_t scaled = <_int64_t>(x * (2.0 ** fd))
    # Clamp to the allowed range if max_bits is given
    if max_bits == 16:
        if scaled > 32767:
            # Scale down further
            while scaled > 32767:
                fd -= 1
                scaled >>= 1
        elif scaled < -32768:
            while scaled < -32768:
                fd -= 1
                scaled >>= 1
    return <_int32_t>scaled, <_int8_t>fd


def convert_cfg_to_fixed(cfg, target='i32'):
    """
    Convert a floating-point configuration to fixed-point format.

    The input dictionary must contain the keys:
        'fudge' (float),
        'window' (float),
        'ntaps' (int),
        'poly' (iterable of floats).

    Args:
        cfg (dict): Floating-point configuration.
        target (str): Either 'i32' or 'i16'.

    Returns:
        dict: Dictionary with fields required by the corresponding
            yarsCfgI32St or yarsCfgI16St structure.
    """
    cdef float fudge = <float>cfg['fudge']
    cdef float window = <float>cfg['window']
    cdef int ntaps = <int>cfg['ntaps']
    cdef object poly_in = cfg['poly']

    # Convert poly to a flat list of floats
    try:
        poly_float = [float(v) for v in poly_in]
    except TypeError:
        raise TypeError("poly must be iterable of numbers")

    # Determine bit width for coefficients
    max_bits = 32 if target == 'i32' else 16

    # Convert fudge and window
    fudge_fixed, fd_fudge = _compute_fixed_value(fudge, max_bits=32)  # fudge is always 32-bit
    window_fixed, fd_window = _compute_fixed_value(window, max_bits=32)

    poly_fixed = []
    fd_poly = []
    for p in poly_float:
        fixed, exp = _compute_fixed_value(p, max_bits)
        poly_fixed.append(fixed)
        fd_poly.append(exp)

    return {
        'fudge': fudge_fixed,
        'fd_fudge': fd_fudge,
        'window': window_fixed,
        'fd_window': fd_window,
        'ntaps': ntaps,
        'npoly': len(poly_float),
        'poly': poly_fixed,
        'fd_poly': fd_poly
    }


def _ver2_seg_arrays(dict cfg):
    """
    Extract and validate spline segment arrays from a ver2 config dict.

    The input dictionary must contain the keys:
        'a_fit', 'b_fit', 'c_fit', 'd_fit' (iterables of floats),
        'ntaps' (int),
        'npu'   (int).

    Optional keys:
        'n_intervals' (int) — if present, checked against len(a_fit).

    Args:
        cfg (dict): Spline configuration (e.g. from make_filter2.make_filter).

    Returns:
        tuple: (a, b, c, d, nseg, ntaps, npu) where a..d are contiguous
            float32 ndarrays, nseg/ntaps/npu are Python ints already
            validated against their C field ranges.
    """
    cdef np.ndarray a = np.ascontiguousarray(cfg['a_fit'], dtype=np.float32)
    cdef np.ndarray b = np.ascontiguousarray(cfg['b_fit'], dtype=np.float32)
    cdef np.ndarray c = np.ascontiguousarray(cfg['c_fit'], dtype=np.float32)
    cdef np.ndarray d = np.ascontiguousarray(cfg['d_fit'], dtype=np.float32)

    cdef int nseg = len(a)
    if len(b) != nseg or len(c) != nseg or len(d) != nseg:
        raise ValueError(
            "a_fit, b_fit, c_fit, d_fit must have the same length")
    if 'n_intervals' in cfg and int(cfg['n_intervals']) != nseg:
        raise ValueError(
            f"n_intervals ({cfg['n_intervals']}) != len(a_fit) ({nseg})")
    if nseg <= 0:
        raise ValueError("empty spline")
    if nseg > 0xFFFFFFFF:
        raise ValueError("nseg overflows uint32_t")

    ntaps = int(cfg['ntaps'])
    if ntaps <= 0 or ntaps > 0xFFFF:
        raise ValueError("ntaps out of uint16_t range")

    npu = int(cfg['npu'])
    if npu <= 0 or npu > 255:
        raise ValueError("npu out of uint8_t range")

    return a, b, c, d, nseg, ntaps, npu


# ------------------------------------------------------------------------------
#  Вспомогательные функции для print_cfg
# ------------------------------------------------------------------------------

def _print_float(cfg, prefix=''):
    """Печать конфигурации в виде чисел с плавающей точкой."""
    print(f"{prefix}fudge  = {cfg['fudge']}")
    print(f"{prefix}window = {cfg['window']}")
    print(f"{prefix}ntaps  = {cfg['ntaps']}")
    print(f"{prefix}npoly = {len(cfg['poly'])}")
    print(f"{prefix}poly  = {list(cfg['poly'])}")


def _print_fixed(cfg, target, prefix=''):
    """Печать конфигурации в фиксированной точке с экспонентами."""
    fixed = convert_cfg_to_fixed(cfg, target=target)
    print(f"{prefix}fudge    = {fixed['fudge']}  (exp {fixed['fd_fudge']})")
    print(f"{prefix}window   = {fixed['window']}  (exp {fixed['fd_window']})")
    print(f"{prefix}ntaps    = {fixed['ntaps']}")
    print(f"{prefix}npoly   = {fixed['npoly']}")
    print(f"{prefix}poly    = {fixed['poly']}")
    print(f"{prefix}fd_poly = {fixed['fd_poly']}")


def _print_c_code(cfg, target, prefix='', name='my_cfg'):
    """
    Генерирует C-код для одной конфигурации (float, i32 или i16).
    """
    if target == 'float':
        poly_vals = list(cfg['poly'])
        fudge = cfg['fudge']
        window = cfg['window']
        ntaps = cfg['ntaps']
        npoly = len(poly_vals)

        float_arr_name = f"poly_float_{name}"
        float_cfg_name = f"cfg_float_{name}"

        print(f"{prefix}// Float configuration '{name}'")
        print(f"{prefix}static const float {float_arr_name}[] = {{{', '.join(map(str, poly_vals))}}};")
        print(f"{prefix}")
        print(f"{prefix}static const yarsCfgF32St {float_cfg_name} = {{")
        print(f"{prefix}    .poly = {float_arr_name},")
        print(f"{prefix}    .fudge = {fudge}f,")
        print(f"{prefix}    .window = {window}f,")
        print(f"{prefix}    .ntaps = {ntaps},")
        print(f"{prefix}    .npoly = {npoly}")
        print(f"{prefix}}};")
    else:
        # i32 или i16
        fixed = convert_cfg_to_fixed(cfg, target=target)
        poly_vals = fixed['poly']
        fd_vals = fixed['fd_poly']
        ntaps = fixed['ntaps']
        npoly = fixed['npoly']
        fudge = fixed['fudge']
        fd_fudge = fixed['fd_fudge']
        window = fixed['window']
        fd_window = fixed['fd_window']

        # Определяем типы для массива коэффициентов
        if target == 'i32':
            ctype = 'int32_t'
            struct_type = 'yarsCfgI32St'
            arr_name = f"poly_i32_{name}"
            fd_arr_name = f"fd_poly_i32_{name}"
            cfg_name = f"cfg_i32_{name}"
        else:  # i16
            ctype = 'int16_t'
            struct_type = 'yarsCfgI16St'
            arr_name = f"poly_i16_{name}"
            fd_arr_name = f"fd_poly_i16_{name}"
            cfg_name = f"cfg_i16_{name}"

        print(f"{prefix}// {target.upper()} fixed-point configuration '{name}'")
        print(f"{prefix}static const {ctype} {arr_name}[] = {{{', '.join(map(str, poly_vals))}}};")
        print(f"{prefix}static const int8_t {fd_arr_name}[] = {{{', '.join(map(str, fd_vals))}}};")
        print(f"{prefix}")
        print(f"{prefix}static const {struct_type} {cfg_name} = {{")
        print(f"{prefix}    .poly = {arr_name},")
        print(f"{prefix}    .fd_poly = {fd_arr_name},")
        print(f"{prefix}    .fudge = {fudge},")
        print(f"{prefix}    .window = {window},")
        print(f"{prefix}    .ntaps = {ntaps},")
        print(f"{prefix}    .npoly = {npoly},")
        print(f"{prefix}    .fd_fudge = {fd_fudge},")
        print(f"{prefix}    .fd_window = {fd_window}")
        print(f"{prefix}}};")


# ------------------------------------------------------------------------------
#  Public function print_cfg (доработанная)
# ------------------------------------------------------------------------------

def print_cfg(cfg, mode=None, prefix='', name='my_cfg'):
    """
    Печатает конфигурацию в заданном представлении.

    Args:
        cfg (dict): Словарь с ключами 'fudge', 'window', 'ntaps', 'poly'.
        mode (int or None): Один из YARS_F32, YARS_I32, YARS_I16 или None.
            Если None, генерируется C-код для всех трёх структур.
        prefix (str): Строка, добавляемая перед каждой строкой вывода.
        name (str): Базовое имя для переменных в C-коде (используется только при mode=None).
    """
    if mode is None:
        # Генерируем C-код для всех трёх типов
        print(f"{prefix}// ===== C-код для конфигурации '{name}' =====")
        _print_c_code(cfg, 'float', prefix=prefix, name=name + '_f32')
        print(f"{prefix}")
        _print_c_code(cfg, 'i32', prefix=prefix, name=name + '_i32')
        print(f"{prefix}")
        _print_c_code(cfg, 'i16', prefix=prefix, name=name + '_i16')
    elif mode == YARS_F32:
        _print_float(cfg, prefix=prefix)
    elif mode == YARS_I32:
        _print_fixed(cfg, target='i32', prefix=prefix)
    elif mode == YARS_I16:
        _print_fixed(cfg, target='i16', prefix=prefix)
    else:
        raise ValueError("mode must be YARS_F32, YARS_I32, YARS_I16 or None")


# ------------------------------------------------------------------------------
#  Public function print_cfg2 (spline-based f32 config, C code)
# ------------------------------------------------------------------------------

def _print_c_code_ver2(cfg, prefix='', name='my_cfg', precision=10):
    """
    Генерирует C-код для spline-конфигурации (yarsCfgF32StVer2).

    Args:
        cfg (dict): Spline configuration (a_fit, b_fit, c_fit, d_fit,
            ntaps, npu; optional n_intervals, fudge, window, half_width,
            spline_max_err).
        prefix (str): Prefix added before every printed line.
        name (str): Base name for generated C symbols.
        precision (int): Number of significant digits for float literals.
    """
    a, b, c, d, nseg, ntaps, npu = _ver2_seg_arrays(cfg)

    seg_name = f"{name}_seg"
    cfg_name = f"{name}_cfg"

    print(f"{prefix}/* ============================================================")
    print(f"{prefix} * Generated by yarspy.print_cfg2 -- do not edit by hand.")
    print(f"{prefix} * config: {name}")
    print(f"{prefix} * ntaps={ntaps}  npu={npu}  nseg={nseg}")
    if 'fudge' in cfg:
        print(f"{prefix} * fudge={cfg['fudge']:.{precision}e}  "
              f"window={cfg.get('window', float('nan')):.{precision}e}")
    if 'half_width' in cfg:
        print(f"{prefix} * half_width={cfg['half_width']:.6f}  "
              f"spline_max_err={cfg.get('spline_max_err', float('nan')):.3e}")
    print(f"{prefix} * ============================================================ */")
    print(f"{prefix}")
    print(f'{prefix}#include "yars.h"')
    print(f"{prefix}")
    print(f"{prefix}YARS_CONST yarsSplineSegF32St {seg_name}[] = {{")
    for i in range(nseg):
        print(f"{prefix}    {{ {a[i]:.{precision}e}f, "
              f"{b[i]:.{precision}e}f, "
              f"{c[i]:.{precision}e}f, "
              f"{d[i]:.{precision}e}f }},   /* {i} */")
    print(f"{prefix}}};")
    print(f"{prefix}")
    print(f"{prefix}YARS_CONST yarsCfgF32StVer2 {cfg_name} = {{")
    print(f"{prefix}    .seg   = {seg_name},")
    print(f"{prefix}    .nseg  = {nseg}u,")
    print(f"{prefix}    .ntaps = {ntaps}u,")
    print(f"{prefix}    .npu   = {npu}u,")
    print(f"{prefix}}};")


def print_cfg2(cfg, prefix='', name='my_cfg', precision=10):
    """
    Печатает C-конфигурацию для spline-ресемплера (yarsCfgF32StVer2).

    Генерирует:
      - YARS_CONST yarsSplineSegF32St <name>_seg[]  (AoS, nseg элементов)
      - YARS_CONST yarsCfgF32StVer2  <name>_cfg     (инициализатор)

    Args:
        cfg (dict): Spline configuration from make_filter2.make_filter().
        prefix (str): Строка, добавляемая перед каждой строкой вывода.
        name (str): Базовое имя для генерируемых C-символов.
        precision (int): Число значащих цифр для float-литералов.

    Raises:
        ValueError: If cfg is invalid or name is not a valid C identifier.
    """
    if not name or not name.isidentifier():
        raise ValueError(
            f"name must be a valid C identifier, got: {name!r}")
    if name[0].isdigit():
        raise ValueError(
            f"name must not start with a digit: {name!r}")

    _print_c_code_ver2(cfg, prefix=prefix, name=name, precision=precision)


# ============================================================================
#  Public functions
# ============================================================================

def sinc(np.ndarray x, int mode=YARS_F32):
    """
    Evaluate the approximated sinc function.

    This function returns sin(pi*x)/(pi*x) using a polynomial approximation
    defined by the YARS_F32_SINC_FINE macro in the C code.

    Args:
        x (np.ndarray): Input argument.
        mode (int): Precision mode, one of YARS_F32, YARS_I32, YARS_I16.
            Default is YARS_F32.

    Returns:
        np.ndarray: Approximated sinc values (float32).
    """
    x32 = x.astype(np.float32)
    cdef float [::1] v_x = x32

    y32 = np.zeros_like(x32)
    cdef float [::1] v_y = y32

    if mode == YARS_I32:
        for i in range(len(x)):
            v_y[i] = yars_i32_sinc(<_int32_t>int(v_x[i] * 2**24)) / 2**30
    elif mode == YARS_I16:
        for i in range(len(x)):
            v_y[i] = yars_i16_sinc(<_int32_t>int(v_x[i] * 2**24)) / 2**14
    else:
        for i in range(len(x)):
            v_y[i] = yars_f32_sinc(v_x[i])

    return y32


def weight(np.ndarray x, dict cfg=None, int mode=YARS_F32):
    """
    Compute filter weights for given phase values.

    Args:
        x (np.ndarray): Array of phase values (floating point).
        cfg (dict, optional): Configuration dictionary with keys:
            'fudge' (float) – scaling multiplier for sinc,
            'window' (float),
            'ntaps' (int),
            'poly' (list or np.ndarray).
            If None, the default configuration is used.
        mode (int): Precision mode, one of YARS_F32, YARS_I32, YARS_I16.
            Default is YARS_F32.

    Returns:
        np.ndarray: Array of weights (same shape as x, dtype float32).
    """
    cdef yarsCfgF32St   _cfg    = yars_f32_defaults
    cdef np.ndarray  _poly
    cdef float [::1] v_poly

    cdef yarsCfgI32St _cfg_i32 = yars_i32_defaults
    cdef np.ndarray  _poly_i32
    cdef _int32_t [::1] v_poly_i32
    cdef np.ndarray  _poly_fd_i32
    cdef _int8_t [::1] v_poly_fd_i32

    cdef yarsCfgI16St _cfg_i16 = yars_i16_defaults
    cdef np.ndarray  _poly_i16
    cdef _int16_t [::1] v_poly_i16
    cdef np.ndarray  _poly_fd_i16
    cdef _int8_t [::1] v_poly_fd_i16

    if cfg:
        # Float config
        _cfg.fudge    = <float>(cfg['fudge'])
        _cfg.window   = <float>(cfg['window'])
        _cfg.ntaps    = <_uint16_t>(cfg['ntaps'])
        _cfg.npoly   = <_uint8_t>len(cfg['poly'])

        _poly     = cfg['poly'].astype(np.float32)
        v_poly    = _poly
        _cfg.poly = &v_poly[0]

        # Fixed configs (i32 and i16)
        # Convert to fixed once and reuse for both if needed
        fixed_i32 = convert_cfg_to_fixed(cfg, target='i32')
        fixed_i16 = convert_cfg_to_fixed(cfg, target='i16')

        # i32
        _cfg_i32.ntaps  = _cfg.ntaps
        _cfg_i32.npoly = _cfg.npoly
        _cfg_i32.fudge = fixed_i32['fudge']
        _cfg_i32.fd_fudge = fixed_i32['fd_fudge']
        _cfg_i32.window = fixed_i32['window']
        _cfg_i32.fd_window = fixed_i32['fd_window']

        _poly_i32 = np.array(fixed_i32['poly'], dtype=np.int32)
        _poly_fd_i32 = np.array(fixed_i32['fd_poly'], dtype=np.int8)
        v_poly_i32 = _poly_i32
        v_poly_fd_i32 = _poly_fd_i32
        _cfg_i32.poly = &v_poly_i32[0]
        _cfg_i32.fd_poly = &v_poly_fd_i32[0]

        # i16
        _cfg_i16.ntaps  = _cfg.ntaps
        _cfg_i16.npoly = _cfg.npoly
        _cfg_i16.fudge = fixed_i16['fudge']
        _cfg_i16.fd_fudge = fixed_i16['fd_fudge']
        _cfg_i16.window = fixed_i16['window']
        _cfg_i16.fd_window = fixed_i16['fd_window']

        _poly_i16 = np.array(fixed_i16['poly'], dtype=np.int16)
        _poly_fd_i16 = np.array(fixed_i16['fd_poly'], dtype=np.int8)
        v_poly_i16 = _poly_i16
        v_poly_fd_i16 = _poly_fd_i16
        _cfg_i16.poly = &v_poly_i16[0]
        _cfg_i16.fd_poly = &v_poly_fd_i16[0]

    x32 = x.astype(np.float32)
    cdef float [::1] v_x = x32

    y32 = np.zeros_like(x32)
    cdef float [::1] v_y = y32

    if mode == YARS_I32:
        for i in range(len(x)):
            v_y[i] = yars_i32_weight(&_cfg_i32, <_int32_t>int(v_x[i] * (2 ** 24))) / (2 ** 30)
    elif mode == YARS_I16:
        for i in range(len(x)):
            v_y[i] = yars_i16_weight(&_cfg_i16, <_int32_t>int(v_x[i] * (2 ** 24))) / (2 ** 14)
    else:
        for i in range(len(x)):
            v_y[i] = yars_f32_weight(&_cfg, v_x[i])

    return y32


def weight2(np.ndarray x, dict cfg=None):
    """
    Compute spline-based filter weights for given phase values.

    This is the second-generation weight function (see yarsCfgF32StVer2
    in yars.h). The config is the spline config returned by
    make_filter2.make_filter().

    Args:
        x (np.ndarray): Array of phase values (floating point).
        cfg (dict, optional): Spline configuration with keys:
            'a_fit', 'b_fit', 'c_fit', 'd_fit' (iterables of floats),
            'ntaps' (int),
            'npu'   (int),
            optionally 'n_intervals' (int).
            If None, the default configuration (yars2_f32_def_cfg:
            79 taps, npu=16, 100 dB) is used.

    Returns:
        np.ndarray: Array of weights (same shape as x, dtype float32).
    """
    cdef yarsCfgF32StVer2 _cfg
    cdef yarsSplineSegF32St* _seg = NULL
    cdef int _nseg = 0
    cdef int _i
    cdef np.ndarray x32
    cdef float [::1] v_x
    cdef np.ndarray y32
    cdef float [::1] v_y

    if cfg is None:
        _cfg = yars2_f32_def_cfg
    else:
        a, b, c, d, nseg, ntaps, npu = _ver2_seg_arrays(cfg)
        _nseg = nseg
        _seg = <yarsSplineSegF32St*>malloc(
            nseg * sizeof(yarsSplineSegF32St))
        if _seg == NULL:
            raise MemoryError("Failed to allocate spline segments")
        for _i in range(nseg):
            _seg[_i].a = <float>a[_i]
            _seg[_i].b = <float>b[_i]
            _seg[_i].c = <float>c[_i]
            _seg[_i].d = <float>d[_i]
        _cfg.seg   = _seg
        _cfg.nseg  = <_uint32_t>nseg
        _cfg.ntaps = <_uint16_t>ntaps
        _cfg.npu   = <_uint8_t>npu

    try:
        x32 = x.astype(np.float32)
        v_x = x32
        y32 = np.zeros_like(x32)
        v_y = y32

        for _i in range(len(x)):
            v_y[_i] = yars_f32_weight_ver2(&_cfg, v_x[_i])

        return y32
    finally:
        if _seg != NULL:
            free(_seg)
            _seg = NULL


# ============================================================================
#  Callback adapters
# ============================================================================

cdef float _yars_input_cb_float(void * py_object) noexcept:
    """
    C callback invoked by yars_f32_run to obtain the next input sample.

    This function extracts the Python callback stored in the Resampler instance
    and calls it. Any exception raised is printed and a zero sample is returned.

    Args:
        py_object (void *): Pointer to a Python Resampler instance.

    Returns:
        float: Next input sample.
    """
    try:
        if not isinstance(<object>py_object, Resampler):
            raise ValueError('Invalid py_self type (must be subclass of Resampler)!')

        py_self = <Resampler>py_object

        callback = py_self._input_cb
        if not callable(callback):
            raise ValueError('callback must be callable!')

        return <float>(callback(py_self))

    except Exception as e:
        print(tb.format_exc())
        return 0.0


cdef float _yars_input_cb_float2(void * py_object) noexcept:
    """
    C callback invoked by yars_f32_run_ver2 to obtain the next input sample.

    Same as _yars_input_cb_float but validates the instance against
    Resampler2.

    Args:
        py_object (void *): Pointer to a Python Resampler2 instance.

    Returns:
        float: Next input sample.
    """
    try:
        if not isinstance(<object>py_object, Resampler2):
            raise ValueError('Invalid py_self type (must be Resampler2)!')

        py_self = <Resampler2>py_object

        callback = py_self._input_cb
        if not callable(callback):
            raise ValueError('callback must be callable!')

        return <float>(callback(py_self))

    except Exception as e:
        print(tb.format_exc())
        return 0.0


cdef _int32_t _yars_input_cb_i32(void * py_object) noexcept:
    """
    C callback invoked by yars_i32_run (fixed-point) to obtain the next input sample.

    Converts the Python float to Q1.31 format.

    Args:
        py_object (void *): Pointer to a Python Resampler instance.

    Returns:
        int32_t: Next input sample in Q1.31 format.
    """
    try:
        if not isinstance(<object>py_object, Resampler):
            raise ValueError('Invalid py_self type (must be subclass of Resampler)!')

        py_self = <Resampler>py_object

        callback = py_self._input_cb
        if not callable(callback):
            raise ValueError('callback must be callable!')

        val = <float>(callback(py_self))
        # Convert to Q1.31
        qn = val * (2. ** 31)
        # Clip to range
        if qn > (2. ** 31 - 1.):
            qn = (2. ** 31 - 1.)
        elif qn < -(2. ** 31):
            qn = -(2. ** 31)

        return <_int32_t>int(qn)

    except Exception as e:
        print(tb.format_exc())
        return 0


cdef _int16_t _yars_input_cb_i16(void * py_object) noexcept:
    """
    C callback invoked by yars_i16_run to obtain the next input sample.

    Converts the Python float to Q1.15 format.

    Args:
        py_object (void *): Pointer to a Python Resampler instance.

    Returns:
        int16_t: Next input sample in Q1.15 format.
    """
    try:
        if not isinstance(<object>py_object, Resampler):
            raise ValueError('Invalid py_self type (must be subclass of Resampler)!')

        py_self = <Resampler>py_object

        callback = py_self._input_cb
        if not callable(callback):
            raise ValueError('callback must be callable!')

        val = <float>(callback(py_self))
        # Convert to Q1.15
        qn = val * (2. ** 15)
        # Clip to range
        if qn > (2. ** 15 - 1.):
            qn = (2. ** 15 - 1.)
        elif qn < -(2. ** 15):
            qn = -(2. ** 15)

        return <_int16_t>int(qn)

    except Exception as e:
        print(tb.format_exc())
        return 0


# ============================================================================
#  Resampler class
# ============================================================================

cdef class Resampler:
    """
    Sample rate converter with fractional delay.

    This class implements a real‑time resampler using a windowed sinc filter.
    It maintains internal state and uses a user‑provided callback to fetch
    input samples on demand.

    Attributes:
        ntaps (int): Number of filter taps (read‑only).
        ratio (float): Current input‑to‑output frequency ratio (f_in / f_out).
            Can be changed dynamically during processing.

    Notes:
        The internal ring buffer size is automatically set to
        ntaps * YARS_MAX_RATIO to support adaptive filtering during
        decimation (see YARS_MAX_RATIO constant).

    Examples:
        >>> def source(res):
        ...     # Return a new input sample each call
        ...     return np.random.randn()
        >>> res = Resampler(input_cb=source, ratio=1.5, mode=YARS_F32)
        >>> for _ in range(10):
        ...     out = res()
        ...     print(out)
    """

    # ---------- Float state and config ----------
    cdef yarsStateF32St state
    cdef yarsCfgF32St cfg
    cdef float* _poly          # coefficients (allocated)
    cdef float* _ring          # ring buffer (allocated)
    cdef int _poly_len         # npoly
    cdef int _ring_len         # ntaps * YARS_MAX_RATIO

    # ---------- I32 state and config ----------
    cdef yarsStateI32St _i32_state
    cdef yarsCfgI32St _i32_cfg
    cdef _int32_t* _i32_poly
    cdef _int8_t*  _i32_fd_poly
    cdef _int32_t* _i32_ring
    cdef int _i32_poly_len
    cdef int _i32_ring_len

    # ---------- I16 state and config ----------
    cdef yarsStateI16St _i16_state
    cdef yarsCfgI16St _i16_cfg
    cdef _int16_t* _i16_poly
    cdef _int8_t*  _i16_fd_poly
    cdef _int16_t* _i16_ring
    cdef int _i16_poly_len
    cdef int _i16_ring_len

    cdef int _mode
    cdef object _input_cb

    # --------------------------------------------------------------------------
    def __cinit__(self, input_cb=None, ratio=1.0, cfg=None, int mode=YARS_F32):
        """
        Инициализация указателей нулями (вызывается до __init__).
        """
        self._poly = NULL
        self._ring = NULL
        self._i32_poly = NULL
        self._i32_fd_poly = NULL
        self._i32_ring = NULL
        self._i16_poly = NULL
        self._i16_fd_poly = NULL
        self._i16_ring = NULL

    # --------------------------------------------------------------------------
    def __init__(self, input_cb=None, ratio=1.0, cfg=None, int mode=YARS_F32):
        """
        Initialize the resampler.

        Args:
            input_cb (callable, optional): A callable that returns the next
                input sample as a float. The callable receives this Resampler
                instance as its only argument. Defaults to None, which will
                cause a ValueError when the resampler is called.
            ratio (float, optional): Initial frequency ratio (f_in / f_out).
                Defaults to 1.0.
            cfg (dict, optional): Custom configuration dictionary with the same
                keys as in `weight()`. If None, the default configuration
                (Kaiser 100 dB, 79 taps) is used.  For fixed-point modes,
                the dictionary is converted automatically.
            mode (int): Precision mode, one of YARS_F32, YARS_I32, YARS_I16.
                Default is YARS_F32.
        """
        self._input_cb = input_cb
        self._mode = mode

        cdef:
            yarsCfgF32St* def_f32_cfg
            yarsCfgI32St* def_i32_cfg
            yarsCfgI16St* def_i16_cfg
            size_t poly_size, ring_size
            int i

        if mode == YARS_F32:
            if cfg is not None:
                # Пользовательская конфигурация
                self.cfg.fudge  = <float>cfg['fudge']
                self.cfg.window = <float>cfg['window']
                self.cfg.ntaps  = <_uint16_t>cfg['ntaps']
                self.cfg.npoly  = <_uint8_t>len(cfg['poly'])
                self._poly_len = self.cfg.npoly

                poly_size = self.cfg.npoly * sizeof(float)
                self._poly = <float*>malloc(poly_size)
                if not self._poly:
                    raise MemoryError("Failed to allocate poly memory")
                # Копируем значения из списка
                for i, val in enumerate(cfg['poly']):
                    self._poly[i] = <float>val
            else:
                # Используем стандартную конфигурацию
                def_f32_cfg = &yars_f32_defaults
                self.cfg = yars_f32_defaults   # копируем структуру
                self._poly_len = self.cfg.npoly
                poly_size = self.cfg.npoly * sizeof(float)
                self._poly = <float*>malloc(poly_size)
                if not self._poly:
                    raise MemoryError("Failed to allocate poly memory")
                memcpy(self._poly, def_f32_cfg.poly, poly_size)

            self.cfg.poly = self._poly

            # Выделяем кольцевой буфер (ntaps * YARS_MAX_RATIO)
            self._ring_len = self.cfg.ntaps * YARS_MAX_RATIO
            ring_size = self._ring_len * sizeof(float)
            self._ring = <float*>malloc(ring_size)
            if not self._ring:
                free(self._poly)
                self._poly = NULL
                raise MemoryError("Failed to allocate ring buffer")
            memset(self._ring, 0, ring_size)
            self.state.ring = self._ring

            # Инициализация состояния
            self.state.freq_ratio = <float>ratio
            self.state.phase = 0.0
            self.state.index = 0

        elif mode == YARS_I32:
            if cfg is not None:
                fixed = convert_cfg_to_fixed(cfg, target='i32')
                self._i32_cfg.ntaps  = <_uint16_t>cfg['ntaps']
                self._i32_cfg.npoly  = <_uint8_t>len(cfg['poly'])
                self._i32_cfg.fudge  = fixed['fudge']
                self._i32_cfg.fd_fudge = fixed['fd_fudge']
                self._i32_cfg.window = fixed['window']
                self._i32_cfg.fd_window = fixed['fd_window']
                self._i32_poly_len = self._i32_cfg.npoly

                # Выделяем память под poly и fd_poly
                poly_size = self._i32_cfg.npoly * sizeof(_int32_t)
                self._i32_poly = <_int32_t*>malloc(poly_size)
                if not self._i32_poly:
                    raise MemoryError("Failed to allocate i32 poly memory")
                for i, val in enumerate(fixed['poly']):
                    self._i32_poly[i] = <_int32_t>val

                fd_size = self._i32_cfg.npoly * sizeof(_int8_t)
                self._i32_fd_poly = <_int8_t*>malloc(fd_size)
                if not self._i32_fd_poly:
                    free(self._i32_poly)
                    self._i32_poly = NULL
                    raise MemoryError("Failed to allocate i32 fd_poly memory")
                for i, val in enumerate(fixed['fd_poly']):
                    self._i32_fd_poly[i] = <_int8_t>val
            else:
                def_i32_cfg = &yars_i32_defaults
                self._i32_cfg = yars_i32_defaults
                self._i32_poly_len = self._i32_cfg.npoly

                poly_size = self._i32_cfg.npoly * sizeof(_int32_t)
                self._i32_poly = <_int32_t*>malloc(poly_size)
                if not self._i32_poly:
                    raise MemoryError("Failed to allocate i32 poly memory")
                memcpy(self._i32_poly, def_i32_cfg.poly, poly_size)

                fd_size = self._i32_cfg.npoly * sizeof(_int8_t)
                self._i32_fd_poly = <_int8_t*>malloc(fd_size)
                if not self._i32_fd_poly:
                    free(self._i32_poly)
                    self._i32_poly = NULL
                    raise MemoryError("Failed to allocate i32 fd_poly memory")
                memcpy(self._i32_fd_poly, def_i32_cfg.fd_poly, fd_size)

            self._i32_cfg.poly = self._i32_poly
            self._i32_cfg.fd_poly = self._i32_fd_poly

            # Кольцевой буфер
            self._i32_ring_len = self._i32_cfg.ntaps * YARS_MAX_RATIO
            ring_size = self._i32_ring_len * sizeof(_int32_t)
            self._i32_ring = <_int32_t*>malloc(ring_size)
            if not self._i32_ring:
                free(self._i32_poly)
                free(self._i32_fd_poly)
                self._i32_poly = NULL
                self._i32_fd_poly = NULL
                raise MemoryError("Failed to allocate i32 ring buffer")
            memset(self._i32_ring, 0, ring_size)
            self._i32_state.ring = self._i32_ring

            self._i32_state.freq_ratio = <_int32_t>int(ratio * (2 ** 24))
            self._i32_state.phase = 0
            self._i32_state.index = 0

        else:  # mode == YARS_I16
            if cfg is not None:
                fixed = convert_cfg_to_fixed(cfg, target='i16')
                self._i16_cfg.ntaps  = <_uint16_t>cfg['ntaps']
                self._i16_cfg.npoly  = <_uint8_t>len(cfg['poly'])
                self._i16_cfg.fudge  = fixed['fudge']
                self._i16_cfg.fd_fudge = fixed['fd_fudge']
                self._i16_cfg.window = fixed['window']
                self._i16_cfg.fd_window = fixed['fd_window']
                self._i16_poly_len = self._i16_cfg.npoly

                poly_size = self._i16_cfg.npoly * sizeof(_int16_t)
                self._i16_poly = <_int16_t*>malloc(poly_size)
                if not self._i16_poly:
                    raise MemoryError("Failed to allocate i16 poly memory")
                for i, val in enumerate(fixed['poly']):
                    self._i16_poly[i] = <_int16_t>val

                fd_size = self._i16_cfg.npoly * sizeof(_int8_t)
                self._i16_fd_poly = <_int8_t*>malloc(fd_size)
                if not self._i16_fd_poly:
                    free(self._i16_poly)
                    self._i16_poly = NULL
                    raise MemoryError("Failed to allocate i16 fd_poly memory")
                for i, val in enumerate(fixed['fd_poly']):
                    self._i16_fd_poly[i] = <_int8_t>val
            else:
                def_i16_cfg = &yars_i16_defaults
                self._i16_cfg = yars_i16_defaults
                self._i16_poly_len = self._i16_cfg.npoly

                poly_size = self._i16_cfg.npoly * sizeof(_int16_t)
                self._i16_poly = <_int16_t*>malloc(poly_size)
                if not self._i16_poly:
                    raise MemoryError("Failed to allocate i16 poly memory")
                memcpy(self._i16_poly, def_i16_cfg.poly, poly_size)

                fd_size = self._i16_cfg.npoly * sizeof(_int8_t)
                self._i16_fd_poly = <_int8_t*>malloc(fd_size)
                if not self._i16_fd_poly:
                    free(self._i16_poly)
                    self._i16_poly = NULL
                    raise MemoryError("Failed to allocate i16 fd_poly memory")
                memcpy(self._i16_fd_poly, def_i16_cfg.fd_poly, fd_size)

            self._i16_cfg.poly = self._i16_poly
            self._i16_cfg.fd_poly = self._i16_fd_poly

            self._i16_ring_len = self._i16_cfg.ntaps * YARS_MAX_RATIO
            ring_size = self._i16_ring_len * sizeof(_int16_t)
            self._i16_ring = <_int16_t*>malloc(ring_size)
            if not self._i16_ring:
                free(self._i16_poly)
                free(self._i16_fd_poly)
                self._i16_poly = NULL
                self._i16_fd_poly = NULL
                raise MemoryError("Failed to allocate i16 ring buffer")
            memset(self._i16_ring, 0, ring_size)
            self._i16_state.ring = self._i16_ring

            self._i16_state.freq_ratio = <_int32_t>int(ratio * (2 ** 24))
            self._i16_state.phase = 0
            self._i16_state.index = 0

    # --------------------------------------------------------------------------
    def __dealloc__(self):
        """Освобождение выделенной памяти."""
        if self._ring:
            free(self._ring)
            self._ring = NULL
        if self._poly:
            free(self._poly)
            self._poly = NULL

        if self._i32_ring:
            free(self._i32_ring)
            self._i32_ring = NULL
        if self._i32_poly:
            free(self._i32_poly)
            self._i32_poly = NULL
        if self._i32_fd_poly:
            free(self._i32_fd_poly)
            self._i32_fd_poly = NULL

        if self._i16_ring:
            free(self._i16_ring)
            self._i16_ring = NULL
        if self._i16_poly:
            free(self._i16_poly)
            self._i16_poly = NULL
        if self._i16_fd_poly:
            free(self._i16_fd_poly)
            self._i16_fd_poly = NULL

    # --------------------------------------------------------------------------
    def __call__(self):
        """
        Compute the next output sample.

        This method advances the resampler by one output sample. It will
        internally fetch as many input samples as needed via the callback.

        Returns:
            float: Next output sample.

        Raises:
            ValueError: If no input callback was provided.
        """
        if self._input_cb is None:
            raise ValueError("No input callback provided.")

        if self._mode == YARS_I32:
            qn_out = yars_i32_run(&self._i32_cfg, &self._i32_state,
                                  _yars_input_cb_i32, <void *>self)
            return <float>qn_out / (2 ** 31)
        elif self._mode == YARS_I16:
            qn_out = yars_i16_run(&self._i16_cfg, &self._i16_state,
                                  _yars_input_cb_i16, <void *>self)
            return <float>qn_out / (2 ** 15)
        else:
            return yars_f32_run(&self.cfg, &self.state,
                                _yars_input_cb_float, <void *>self)

    # --------------------------------------------------------------------------
    @property
    def ntaps(self):
        """
        int: Number of filter taps (read‑only).
        """
        if self._mode == YARS_I32:
            return self._i32_cfg.ntaps
        elif self._mode == YARS_I16:
            return self._i16_cfg.ntaps
        else:
            return self.cfg.ntaps

    # --------------------------------------------------------------------------
    @property
    def ratio(self):
        """
        float: Current input‑to‑output frequency ratio (f_in / f_out).
        """
        if self._mode == YARS_I32:
            return <float>self._i32_state.freq_ratio / (2 ** 24)
        elif self._mode == YARS_I16:
            return <float>self._i16_state.freq_ratio / (2 ** 24)
        else:
            return self.state.freq_ratio

    @ratio.setter
    def ratio(self, value):
        """
        Set the frequency ratio dynamically.

        Args:
            value (float): New ratio (must be positive).
        """
        if self._mode == YARS_I32:
            self._i32_state.freq_ratio = <_int32_t>int(value * (2 ** 24))
        elif self._mode == YARS_I16:
            self._i16_state.freq_ratio = <_int32_t>int(value * (2 ** 24))
        else:
            self.state.freq_ratio = <float>value


# ============================================================================
#  Resampler2 class (spline-based f32)
# ============================================================================

cdef class Resampler2:
    """
    Spline-based sample rate converter with fractional delay.

    This is the second-generation resampler. It uses a cubic-spline
    weight function (see yarsCfgF32StVer2 in yars.h) instead of the
    polynomial-windowed sinc used by Resampler.

    Attributes:
        ntaps (int): Number of filter taps (read‑only).
        ratio (float): Current input‑to‑output frequency ratio (f_in / f_out).
            Can be changed dynamically during processing.

    Notes:
        If `cfg` is None, the default configuration `yars2_f32_def_cfg`
        (79 taps, npu=16, 100 dB) is used. The internal ring buffer size is
        automatically set to ntaps * YARS_MAX_RATIO.

    Examples:
        >>> from yarspy import Resampler2
        >>> def source(res):
        ...     return np.random.randn()
        >>> # Default config (79 taps, npu=16, 100 dB)
        >>> res = Resampler2(input_cb=source, ratio=1.5)
        >>> for _ in range(10):
        ...     out = res()
        ...     print(out)

        Or with an explicit spline config:
        >>> from make_filter2 import make_filter
        >>> cfg, *_ = make_filter(79, 100.0, oversample=2000, npu=16,
        ...                       verbose=False)
        >>> res = Resampler2(input_cb=source, ratio=1.5, cfg=cfg)
    """

    # ---------- Float ver2 (spline) state and config ----------
    cdef yarsStateF32St state
    cdef yarsCfgF32StVer2 cfg
    cdef yarsSplineSegF32St* _seg
    cdef float* _ring
    cdef int _nseg
    cdef int _ring_len
    cdef object _input_cb

    # --------------------------------------------------------------------------
    def __cinit__(self, input_cb=None, ratio=1.0, cfg=None):
        """
        Инициализация указателей нулями (вызывается до __init__).
        """
        self._seg = NULL
        self._ring = NULL
        self._nseg = 0
        self._ring_len = 0

    # --------------------------------------------------------------------------
    def __init__(self, input_cb=None, ratio=1.0, cfg=None):
        """
        Initialize the spline-based resampler.

        Args:
            input_cb (callable, optional): A callable that returns the next
                input sample as a float. The callable receives this Resampler2
                instance as its only argument. Defaults to None, which will
                cause a ValueError when the resampler is called.
            ratio (float, optional): Initial frequency ratio (f_in / f_out).
                Defaults to 1.0.
            cfg (dict, optional): Spline configuration from
                make_filter2.make_filter() with keys 'a_fit', 'b_fit',
                'c_fit', 'd_fit', 'ntaps', 'npu' (and optionally
                'n_intervals'). If None, the default configuration
                (yars2_f32_def_cfg: 79 taps, npu=16, 100 dB) is used.

        Raises:
            ValueError: If cfg is invalid.
            MemoryError: If memory allocation fails.
        """
        cdef:
            size_t ring_size
            int i
            int ntaps

        self._input_cb = input_cb

        if cfg is None:
            # Default static config: seg points to static array, not ours
            self.cfg = yars2_f32_def_cfg
            self._seg = NULL
            self._nseg = 0
            ntaps = <int>self.cfg.ntaps
        else:
            a, b, c, d, nseg, ntaps_py, npu = _ver2_seg_arrays(cfg)
            ntaps = ntaps_py

            self._nseg = nseg
            self._seg = <yarsSplineSegF32St*>malloc(
                nseg * sizeof(yarsSplineSegF32St))
            if self._seg == NULL:
                raise MemoryError("Failed to allocate spline segments")
            for i in range(nseg):
                self._seg[i].a = <float>a[i]
                self._seg[i].b = <float>b[i]
                self._seg[i].c = <float>c[i]
                self._seg[i].d = <float>d[i]

            self.cfg.seg   = self._seg
            self.cfg.nseg  = <_uint32_t>nseg
            self.cfg.ntaps = <_uint16_t>ntaps
            self.cfg.npu   = <_uint8_t>npu

        # Ring buffer (same as f32)
        self._ring_len = ntaps * YARS_MAX_RATIO
        ring_size = self._ring_len * sizeof(float)
        self._ring = <float*>malloc(ring_size)
        if not self._ring:
            if self._seg:
                free(self._seg)
                self._seg = NULL
                self._nseg = 0
            raise MemoryError("Failed to allocate ring buffer")
        memset(self._ring, 0, ring_size)
        self.state.ring = self._ring

        # State
        self.state.freq_ratio = <float>ratio
        self.state.phase = 0.0
        self.state.index = 0

    # --------------------------------------------------------------------------
    def __dealloc__(self):
        """Освобождение выделенной памяти."""
        if self._seg:
            free(self._seg)
            self._seg = NULL
            self._nseg = 0
        if self._ring:
            free(self._ring)
            self._ring = NULL

    # --------------------------------------------------------------------------
    def __call__(self):
        """
        Compute the next output sample.

        This method advances the resampler by one output sample. It will
        internally fetch as many input samples as needed via the callback.

        Returns:
            float: Next output sample.

        Raises:
            ValueError: If no input callback was provided.
        """
        if self._input_cb is None:
            raise ValueError("No input callback provided.")

        return yars_f32_run_ver2(&self.cfg, &self.state,
                                 _yars_input_cb_float2, <void *>self)

    # --------------------------------------------------------------------------
    @property
    def ntaps(self):
        """
        int: Number of filter taps (read‑only).
        """
        return self.cfg.ntaps

    # --------------------------------------------------------------------------
    @property
    def ratio(self):
        """
        float: Current input‑to‑output frequency ratio (f_in / f_out).
        """
        return self.state.freq_ratio

    @ratio.setter
    def ratio(self, value):
        """
        Set the frequency ratio dynamically.

        Args:
            value (float): New ratio (must be positive).
        """
        self.state.freq_ratio = <float>value
