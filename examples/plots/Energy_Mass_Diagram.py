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
sounding as a skew-T log-p diagram, or at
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

col_names = ['pressure', 'height', 'temperature', 'dewpoint', 'direction', 'speed']
df = pd.read_fwf(get_test_data('may22_sounding.txt', as_file_obj=False),
                 skiprows=5, usecols=[0, 1, 2, 3, 6, 7], names=col_names)
df = df.dropna(subset=('temperature', 'dewpoint')).reset_index(drop=True)
df = df[df['pressure'] >= 100]

p = df['pressure'].values * units.hPa
z = df['height'].values * units.m
T = df['temperature'].values * units.degC
Td = df['dewpoint'].values * units.degC
q = mpcalc.specific_humidity_from_dewpoint(p, Td)
u, v = mpcalc.wind_components(df['speed'].values * units.knots,
                              df['direction'].values * units.degrees)

###########################################
# The basic diagram: the three static energy profiles, with latent energy shaded, lines
# showing the moist static energy this sounding would have at fixed relative humidities,
# and wind barbs. As with `~metpy.plots.SkewT`, the figure is not shown until
# ``plt.show()``, and the axes stay available as ``emd.ax`` for any adjustment.

fig = plt.figure(figsize=(10, 8))
emd = EnergyMassDiagram(fig)
emd.plot_profile(p, T, q, z)
emd.plot_relative_humidity_lines()
shown = p >= emd.profile['pressure'][-1]  # Levels kept below the sounding's plotted top
emd.plot_barbs(p[shown][::3], u[shown][::3], v[shown][::3])
emd.ax.legend(loc='center left')

###########################################
# The full diagram, in one call. The lifted parcel's dry static energy and humidity are
# mass-weighted means over the lowest 50 hPa (``mixed_layer_depth``), marked by the pale
# green box at the bottom, centered on the parcel's :math:`h`. The diagram finds that
# parcel's LCL (thin orange line) and LFC itself, so mixed-layer CAPE and CIN are the
# matching values to print. The sounding is cut off at its convective top, above which no
# lower-tropospheric parcel can be buoyant; pass ``ptop`` to show more.
#
# With ``entrain=True``, 7 parcels of varied starting energy (``parcel_h_std``) each
# entrain at 4 rates, shaded from dark green (0.25 /km) to light green (2 /km); the single
# vertical line is the mean parcel lifted without entrainment. Paths are paler below the
# LCL, where comparing :math:`h` with :math:`h_s` does not test buoyancy. Each parcel stops
# where it is no longer buoyant, and the side panel shows where they detrain, with those
# never buoyant as a spike at the LCL. Every parcel's path steps right by :math:`L_f q_c` at
# the 0 degC level, where up to 1 g/kg of carried condensate (``max_condensate``) freezes,
# a sharp marker of that level.
#
# The red whiskers show how :math:`h_s` changes under a 10 hPa adiabatic displacement up or
# down; :math:`s` and :math:`h` do not change at all. ``ruling=True`` instead rules the
# whole diagram with :math:`h_s` along dry adiabats, to which the whiskers are tangent.
# Buoyancy shading and virtual-temperature corrections are available as options, but off
# by default: the curve crossings tell the story.

cape, cin = mpcalc.mixed_layer_cape_cin(p, T, Td, depth=50 * units.hPa)

fig = plt.figure(figsize=(12, 8))
emd = EnergyMassDiagram(fig, rect=(0.08, 0.08, 0.7, 0.85))
emd.plot_sounding(p, T, q, z, u, v, entrain=True)

lcl_p = emd.profile['lcl_pressure']
lfc_p = emd.profile['lfc_pressure']
emd.ax.text(0.6, 0.62,
            f'Mixed-layer parcel (50 hPa)\nCAPE = {cape.m:.0f} J/kg\n'
            f'CIN = {cin.m:.0f} J/kg\nLCL = {lcl_p.m:.0f} hPa\nLFC = {lfc_p.m:.0f} hPa',
            transform=emd.ax.transAxes, va='top', fontsize=10,
            bbox={'facecolor': 'white', 'alpha': 0.8})

# A hodograph inset can be added as for a skew-T, with ``inset_axes`` and
# `~metpy.plots.Hodograph`; the wind barbs are usually enough here.

###########################################
# For teaching: energy is area on this diagram. Reference boxes, placed wherever the
# caller likes, show a day of radiative cooling and of surface enthalpy flux at the same
# scale as the sounding. The axis limits can be changed after plotting; set them before
# placing the boxes.

fig = plt.figure(figsize=(10, 8))
emd = EnergyMassDiagram(fig)
emd.plot_profile(p, T, q, z)
emd.plot_parcel()
emd.ax.set_xlim(250, 360)
emd.add_rce_reference(position=262 * units('kJ/kg'))

plt.show()
