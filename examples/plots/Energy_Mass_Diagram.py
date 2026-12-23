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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import pandas as pd

import metpy.calc as mpcalc
from metpy.cbook import get_test_data
from metpy.plots import EnergyMassDiagram, Hodograph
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
emd.plot_barbs(p, u, v)
emd.ax.legend(loc='center left')

###########################################
# The full diagram. The lifted parcel's dry static energy and humidity are mass-weighted
# means over the lowest 50 hPa (set ``mixed_layer_depth`` in
# `~metpy.plots.EnergyMassDiagram.plot_profile` to change that), and the diagram finds that
# parcel's LCL and LFC itself, so mixed-layer CAPE and CIN are the matching values to print.
# Below the LCL the parcel path is faint, and buoyancy is judged by virtual dry static
# energy :math:`s_v` (dotted): the parcel's dotted green line against the environment's
# dotted black. Above it, buoyancy is judged by :math:`h` against :math:`h_{s,v}` (dotted
# red). Negative buoyancy below the LFC is shaded purple, positive green. Also shown are
# adiabatic displacement whiskers, an ensemble of entraining parcels with the distribution
# of their detrainment levels, wind barbs, and a hodograph inset placed with ordinary
# matplotlib tools.

ml_depth = 50 * units.hPa
cape, cin = mpcalc.mixed_layer_cape_cin(p, T, Td, depth=ml_depth)

fig = plt.figure(figsize=(12, 8))
emd = EnergyMassDiagram(fig, rect=(0.08, 0.08, 0.7, 0.85))
emd.plot_profile(p, T, q, z, mixed_layer_depth=ml_depth)
emd.plot_relative_humidity_lines()
emd.plot_entraining_parcels()
emd.plot_detrainment_histogram()
emd.plot_parcel()
emd.shade_cape()
emd.shade_cin()
lcl_p = emd.profile['lcl_pressure']
lfc_p = emd.profile['lfc_pressure']
emd.mark_level(lcl_p, color='darkorange')
emd.mark_level(lfc_p, color='magenta')
emd.plot_displacement_whiskers()
emd.plot_barbs(p[::2], u[::2], v[::2])

emd.ax.legend(loc='center left')
emd.ax.text(0.6, 0.62,
            f'Mixed-layer parcel ({ml_depth.m:.0f} hPa)\nCAPE = {cape.m:.0f} J/kg\n'
            f'CIN = {cin.m:.0f} J/kg\nLCL = {lcl_p.m:.0f} hPa\nLFC = {lfc_p.m:.0f} hPa',
            transform=emd.ax.transAxes, va='top', fontsize=10,
            bbox={'facecolor': 'white', 'alpha': 0.8})

ax_hod = inset_axes(emd.ax, '30%', '30%', loc='upper left')
hodo = Hodograph(ax_hod, component_range=60)
hodo.add_grid(increment=20)
hodo.plot_colormapped(u, v, z)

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
