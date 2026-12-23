# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the `energy_mass` module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import metpy.calc as mpcalc
from metpy.constants import Cp_d, g
from metpy.plots import EnergyMassDiagram
from metpy.plots.energy_mass import _hydrostatic_height
from metpy.testing import assert_almost_equal, autoclose_figure
from metpy.units import units


@pytest.fixture
def sounding():
    """Return a simple, conditionally unstable tropical-like sounding."""
    p = np.linspace(1000, 150, 60) * units.hPa
    t = mpcalc.parcel_profile(p, 28 * units.degC, 24 * units.degC).to('degC')
    t = t - np.interp(p.m, [150, 600, 1000], [4, 2, 0]) * units.delta_degC
    rh = np.interp(p.m, [150, 500, 850, 1000], [0.3, 0.4, 0.7, 0.85])
    q = mpcalc.specific_humidity_from_mixing_ratio(
        mpcalc.mixing_ratio_from_relative_humidity(p, t, rh))
    return p, t, q


@pytest.mark.mpl_image_compare(remove_text=True, style='default', tolerance=0.1)
def test_energy_mass_api(sounding):
    """Test the EnergyMassDiagram API, drawing every layer."""
    p, t, q = sounding
    fig = plt.figure(figsize=(10, 8))
    emd = EnergyMassDiagram(fig, rect=(0.08, 0.08, 0.72, 0.85))
    emd.plot_profile(p, t, q)
    emd.plot_relative_humidity_lines()
    emd.plot_relative_humidity_lines()  # Call again to hit removal
    emd.plot_entraining_parcels(seed=0, ensemble_size=5)
    emd.plot_detrainment_histogram()
    emd.plot_parcel()
    emd.shade_cape()
    emd.mark_level(900 * units.hPa, color='darkorange')
    emd.plot_displacement_whiskers()
    emd.add_rce_reference()
    return fig


def test_energy_mass_subplot_rect_conflict():
    """Test that subplot and rect are mutually exclusive."""
    with autoclose_figure() as fig, pytest.raises(ValueError):
        EnergyMassDiagram(fig, subplot=(1, 1, 1), rect=(0.1, 0.1, 0.8, 0.8))


def test_energy_mass_subplot_int():
    """Test passing a three-digit integer subplot."""
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig, subplot=111)
        assert emd.ax in fig.axes


def test_energy_mass_needs_profile():
    """Test that layers which use the profile complain if there is none."""
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        with pytest.raises(ValueError, match='plot_profile'):
            emd.plot_parcel()
        with pytest.raises(ValueError, match='plot_entraining_parcels'):
            emd.plot_detrainment_histogram()


def test_hydrostatic_height_matches_standard_atmosphere():
    """Test the integrated height against the standard atmosphere."""
    p = np.linspace(1013.25, 200, 50) * units.hPa
    z_std = mpcalc.pressure_to_height_std(p)
    t_std = (288.15 * units.K - 6.5 * units('K/km') * z_std).to('degC')
    z = _hydrostatic_height(p, t_std, np.zeros(p.size) * units('kg/kg'), 0 * units.m)
    assert_almost_equal(z, z_std.to('m'), -1)


def test_profile_height_default(sounding):
    """Test that height is integrated when not given, from surface_height."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, surface_height=100 * units.m)
        assert_almost_equal(emd.profile['height'][0], 100 * units.m)
        assert np.all(np.diff(emd.profile['height'].m) > 0)


def test_rce_reference_areas_balance():
    """Test that box areas are energies: a balancing flux gives equal areas."""
    rate = 1.3 * units('K/day')
    layer = [1000, 200] * units.hPa
    # Surface flux that exactly balances a day of cooling of the layer
    balancing_flux = (Cp_d * rate * (layer[0] - layer[1]) / g).to('W/m^2')
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        cooling, flux = emd.add_rce_reference(cooling_rate=rate, cooling_layer=layer,
                                              surface_flux=balancing_flux)

        def area(poly):
            xy = poly.get_xy()
            return np.ptp(xy[:, 0]) * np.ptp(xy[:, 1])

        assert area(cooling) == pytest.approx(area(flux))
        assert np.ptp(cooling.get_xy()[:, 0]) == pytest.approx((Cp_d * rate * units.day)
                                                               .m_as('kJ/kg'))


def test_entraining_parcels_reproducible(sounding):
    """Test that a seed makes the parcel ensemble reproducible, and undilute is deepest."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        rates = np.array([0, 0.5, 1.0]) / units.km
        first = emd.plot_entraining_parcels(rates, ensemble_size=3, seed=42)
        second = emd.plot_entraining_parcels(rates, ensemble_size=3, seed=42)
        assert_almost_equal(first, second)
        # With no spread, the undilute parcel detrains highest (lowest pressure)
        tops = emd.plot_entraining_parcels(rates, surface_mse_spread=0 * units('J/kg'),
                                           ensemble_size=1)
        assert tops[0] == tops.min()
