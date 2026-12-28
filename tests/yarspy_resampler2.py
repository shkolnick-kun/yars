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

#==============================================================================
import os
import sys

SRC_PATH = os.path.dirname(os.path.dirname(__file__))

#------------------------------------------------------------------------------
# Add filter design things to path
FD_PATH = os.path.join(SRC_PATH, 'filter_design')
sys.path.append(FD_PATH)
from make_filter2 import make_filter

# #------------------------------------------------------------------------------
# # Build and import extension
# import pyximport
# EXT_PATH = os.path.join(os.path.join(SRC_PATH, 'src'), 'yarspy')
# sys.path.insert(0, EXT_PATH)
# pyximport.install(pyimport=True, reload_support=True)
import yarspy

#==============================================================================

N = 1000

f  = 8
px = np.array([0.001 * i for i in range(N)]) * f
x = 0.999 * np.sin(2 * np.pi * px)

ratio = 10.24

# ---------------------------------------------------------------------------
# Explicit spline config (same parameters as the default one)
# ---------------------------------------------------------------------------
# config, stop_atten, stop_start, minus3db, y_test, x_test = make_filter(
#     79, 100.0, oversample=2000, npu=16, fitter='wls', verbose=True
# )

# ---------------------------------------------------------------------------
# Run 1: default config (cfg=None)
# ---------------------------------------------------------------------------
cur = 0
def _input_cb_default(*args):
    global cur
    if cur < len(x):
        ret = x[cur]
    else:
        ret = 0
    cur += 1
    return ret

resample_x_def = yarspy.Resampler2(_input_cb_default, ratio)

yl_def = []
while cur < len(x):
    yl_def.append(resample_x_def())

y_def = np.array(yl_def)
py_def = np.array([0.001 * i for i in range(len(y_def))]) * f * ratio

# ---------------------------------------------------------------------------
# Run 2: explicit config
# ---------------------------------------------------------------------------
# cur = 0
# def _input_cb_cfg(*args):
#     global cur
#     if cur < len(x):
#         ret = x[cur]
#     else:
#         ret = 0
#     cur += 1
#     return ret

# resample_x_cfg = yarspy.Resampler2(_input_cb_cfg, ratio, cfg=config)

# yl_cfg = []
# while cur < len(x):
#     yl_cfg.append(resample_x_cfg())

# y_cfg = np.array(yl_cfg)
# py_cfg = np.array([0.001 * i for i in range(len(y_cfg))]) * f * ratio

# ---------------------------------------------------------------------------
# Compare the two runs
# ---------------------------------------------------------------------------
# n = min(len(y_def), len(y_cfg))
# e = y_def[:n].astype(np.float64) - y_cfg[:n].astype(np.float64)
# print("\n# Resampler2 default vs explicit cfg:")
# print(f"#   len(y_def) = {len(y_def)}, len(y_cfg) = {len(y_cfg)}")
# print(f"#   max|e| = {np.max(np.abs(e)):.6e}")
# print(f"#   ntaps(def) = {resample_x_def.ntaps}, ntaps(cfg) = {resample_x_cfg.ntaps}")

# print("\nFinal errors:")
# print(np.max(e), np.min(e))

print(f"ratio = {ratio}")
print(f"#   len(y_def) = {len(y_def)}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
plt.figure()
plt.plot(px, x, '.-', label='Input')
plt.plot(py_def, y_def, '*-', label='Resampled (default cfg)')
# plt.plot(py_cfg, y_cfg, 'x--', label='Resampled (explicit cfg)')
plt.legend()
plt.grid(True)
plt.title('Resampler2: default vs explicit cfg')
plt.show()
