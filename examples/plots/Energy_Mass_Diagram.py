# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""
===================
Energy-Mass Diagram
===================

Plot a sounding as specific static energies against pressure.

Dry static energy :math:`s`, moist static energy :math:`h`, and saturation moist static
energy :math:`h_s` share one energy axis, and pressure (a mass coordinate) runs linearly
down the other. An undilute parcel conserves :math:`h`, so its path is a vertical line, and
it is buoyant where that line lies right of the red :math:`h_s` curve. Compare the same
sounding drawn on a skew-T log-p diagram in the Simple Sounding example, or at
https://xkcd.com/3032/.
"""

import matplotlib.pyplot as plt
import pandas as pd

import metpy.calc as mpcalc
from metpy.cbook import get_test_data
from metpy.plots import EnergyMassDiagram
from metpy.units import units

###########################################
# Read MetPy's sample sounding and give the columns units. Rows missing temperature or
# dewpoint are dropped. Specific humidity comes from dewpoint here; with a radiosonde's
# measured relative humidity, use `~metpy.calc.specific_humidity_from_mixing_ratio` and
# `~metpy.calc.mixing_ratio_from_relative_humidity` instead.

col_names = ['pressure', 'height', 'temperature', 'dewpoint']
df = pd.read_fwf(get_test_data('may4_sounding.txt', as_file_obj=False),
                 skiprows=5, usecols=[0, 1, 2, 3], names=col_names)
df = df.dropna(subset=('temperature', 'dewpoint')).reset_index(drop=True)
df = df[df['pressure'] >= 100]

p = df['pressure'].values * units.hPa
z = df['height'].values * units.m
T = df['temperature'].values * units.degC
Td = df['dewpoint'].values * units.degC
q = mpcalc.specific_humidity_from_dewpoint(p, Td)

###########################################
# The basic diagram: the three static energy profiles, with latent energy shaded, and
# lines showing the moist static energy this sounding would have at fixed relative
# humidities.

fig = plt.figure(figsize=(10, 8))
emd = EnergyMassDiagram(fig)
emd.plot_profile(p, T, q, z)
emd.plot_relative_humidity_lines()
emd.ax.legend(loc='upper right')

###########################################
# The full diagram: the undilute surface parcel and its buoyant area, LCL and LFC marks,
# adiabatic displacement whiskers, an ensemble of entraining parcels with the
# distribution of their detrainment levels, and reference boxes showing a day of
# radiative-convective equilibrium energy flow to the same scale.

lcl_p, _ = mpcalc.lcl(p[0], T[0], Td[0])
lfc_p, _ = mpcalc.lfc(p, T, Td)
cape, cin = mpcalc.cape_cin(p, T, Td, mpcalc.parcel_profile(p, T[0], Td[0]))

fig = plt.figure(figsize=(12, 8))
emd = EnergyMassDiagram(fig, rect=(0.08, 0.08, 0.72, 0.85))
emd.plot_profile(p, T, q, z)
emd.plot_relative_humidity_lines()
emd.plot_entraining_parcels(seed=4)
emd.plot_detrainment_histogram()
emd.plot_parcel()
emd.shade_cape()
emd.mark_level(lcl_p, color='darkorange')
emd.mark_level(lfc_p, color='magenta')
emd.plot_displacement_whiskers()
emd.add_rce_reference()

emd.ax.text(0.02, 0.98,
            f'CAPE = {cape.m:.0f} J/kg\nCIN = {cin.m:.0f} J/kg\n'
            f'LCL = {lcl_p.m:.0f} hPa\nLFC = {lfc_p.m:.0f} hPa',
            transform=emd.ax.transAxes, va='top', fontsize=10,
            bbox={'facecolor': 'white', 'alpha': 0.8})
emd.ax.legend(['$s$', '$h$', '$h_s$'], loc='upper right')

plt.show()
