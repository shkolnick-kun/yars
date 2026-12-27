#!/usr/bin/env python3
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

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['agg.path.chunksize'] = 10000

#==============================================================================
import os
import sys

SRC_PATH = os.path.dirname(os.path.dirname(__file__))

#------------------------------------------------------------------------------
# Add filter design things to path
FD_PATH = os.path.join(SRC_PATH, 'filter_design')
sys.path.append(FD_PATH)
from make_filter2 import make_filter, _compute_N_wf, _make_spline_weight_fn

# #------------------------------------------------------------------------------
# # Build and import extension
# import pyximport
# EXT_PATH = os.path.join(os.path.join(SRC_PATH, 'src'), 'yarspy')
# sys.path.insert(0, EXT_PATH)
# pyximport.install(pyimport=True, reload_support=True)
import yarspy

#==============================================================================

taps = 79
attenuation = 100.0
oversample = 2000
npu = 16

config, stop_atten, stop_start, minus3db, y_test, x_test = make_filter(
    taps, attenuation, oversample=oversample, npu=npu,
    fitter='wls', verbose=True
)

# ---------------------------------------------------------------------------
# Reference weight: Python spline evaluated at x_test (m / oversample)
# ---------------------------------------------------------------------------
spline_view = {
    'a_fit':  config['a_fit'],
    'b_fit':  config['b_fit'],
    'c_fit':  config['c_fit'],
    'd_fit':  config['d_fit'],
    'npu'  :  config['npu'  ],
}
w_spline = _make_spline_weight_fn(spline_view)
y_ref = w_spline(x_test)

# ---------------------------------------------------------------------------
# C-side weight via yarspy.weight2
# ---------------------------------------------------------------------------
y = yarspy.weight2(x_test, config)

# ---------------------------------------------------------------------------
# Compare C vs Python spline
# ---------------------------------------------------------------------------
e = y.astype(np.float64) - y_ref.astype(np.float64)

print("\n# weight2 vs Python spline (x_test):")
print(f"#   max|e| = {np.max(np.abs(e)):.6e}")
print(f"#   min(e) = {np.min(e):.6e}")
print(f"#   max(e) = {np.max(e):.6e}")

# ---------------------------------------------------------------------------
# Compare C weight vs Python impulse response from make_filter (normalised)
# ---------------------------------------------------------------------------
e_ir = y.astype(np.float64) - y_test.astype(np.float64)

print("\n# weight2 vs make_filter impulse response (x_test):")
print(f"#   max|e| = {np.max(np.abs(e_ir)):.6e}")

# ---------------------------------------------------------------------------
# C config dump (for inspection)
# ---------------------------------------------------------------------------
print("\n#   Spline config:")
print(f"#   length           : {config['ntaps']}")
print(f"#   Fudge            : {config['fudge']:.10e}")
print(f"#   Window factor    : {config['window']:.10e}")
print(f"#   npu              : {config['npu']}")
print(f"#   n_intervals      : {config['n_intervals']}")
print(f"#   spline_max_err   : {config['spline_max_err']:.6e}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
plt.figure()
plt.plot(x_test, y_ref, label='Python spline')
plt.plot(x_test, y, '--', label='C weight2')
plt.legend()
plt.grid(True)
plt.title('Weight: C weight2 vs Python spline')
plt.show()

plt.figure()
plt.plot(x_test, e)
plt.grid(True)
plt.title('weight2 - Python spline')
plt.show()

print("\nFinal errors:")
print(np.max(e), np.min(e))
