# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the `energy_mass` module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import metpy.calc as mpcalc
from metpy.constants import Cp_d, g, Lf
from metpy.plots import EnergyMassDiagram
from metpy.plots.energy_mass import (_convective_top, _gaussian_representatives,
                                     _hydrostatic_height, _parcel_top, _rate_colors,
                                     _split_path, _thin_levels)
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
    emd.plot_entraining_parcels(ensemble_size=5)
    emd.plot_detrainment_histogram()
    emd.plot_parcel_source()
    emd.plot_parcel()
    emd.shade_cape()
    emd.shade_cin()
    emd.mark_level(900 * units.hPa, color='darkorange')
    emd.plot_displacement_whiskers()
    wind = np.linspace(-10, 30, p.size) * units('m/s')
    emd.plot_barbs(p[::4], wind[::4], wind[::4] / 2)
    emd.ax.set_xlim(250, 370)  # Limits can be set after plotting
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


def test_entraining_parcels_symmetric_and_repeatable(sounding):
    """Test that the parcel ensemble is deterministic and the undilute parcel is deepest."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        rates = np.array([0, 0.5, 1.0]) / units.km
        first = emd.plot_entraining_parcels(rates, ensemble_size=3)
        second = emd.plot_entraining_parcels(rates, ensemble_size=3)
        assert_almost_equal(first, second)
        # With no spread, the undilute parcel detrains highest (lowest pressure)
        tops = emd.plot_entraining_parcels(rates, parcel_h_std=0 * units('J/kg'),
                                           ensemble_size=1)
        assert tops[0] == tops.min()


def test_gaussian_representatives():
    """Test that the starting offsets are symmetric normal quantiles."""
    offsets = _gaussian_representatives(2000., 5)
    assert_almost_equal(offsets, -offsets[::-1])
    assert offsets[2] == 0
    assert_almost_equal(offsets[-1], 2000 * 1.28155, 1)


def test_entraining_parcels_coarse_sounding_no_overshoot(sounding):
    """Test that a parcel stays between its start and the environment on coarse levels."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p[::6], t[::6], q[::6])
        emd.plot_entraining_parcels(np.array([3.]) / units.km,
                                    parcel_h_std=0 * units('J/kg'), ensemble_size=1)
        h = emd.ax.collections[-1].get_segments()[0][:, 0]
        mse = emd.profile['mse'].m_as('kJ/kg')[:len(h)]
        assert np.all(h >= mse.min() - 1e-9)
        assert np.all(h <= h[0] + 1e-9)


def test_mixed_layer_parcel(sounding):
    """Test that the lifted parcel is the mixed-layer mean, with a settable depth."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, mixed_layer_depth=100 * units.hPa)
        prof = emd.profile
        expected = mpcalc.mixed_layer(p, prof['mse'], depth=100 * units.hPa)[0]
        assert_almost_equal(prof['parcel_mse'], expected)
        assert prof['pressure'][prof['mixed_layer_top']] <= 900 * units.hPa


def test_fit_energy_limits(sounding):
    """Test that the energy axis floats with the data and refits to new y limits."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        left, right = emd.ax.get_xlim()
        assert left <= emd.profile['dse'].m_as('kJ/kg').min() - 5
        assert left % 10 == 0 and right % 10 == 0
        emd.ax.set_ylim(1000, 700)
        _, right_low = emd.fit_energy_limits()
        assert right_low <= right


def test_plot_barbs_plot_units():
    """Test barb unit conversion, and the error when units are missing."""
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        p = [1000, 500] * units.hPa
        emd.plot_barbs(p, [10, 20] * units('m/s'), [0, 5] * units('m/s'),
                       plot_units='knots')
        with pytest.raises(ValueError, match='units must be attached'):
            emd.plot_barbs(p, [10, 20], [0, 5], plot_units='knots')


def test_virtual_saturation_mse_matches_environment_tv(sounding):
    """Test that a saturated parcel with h = h_sv has the environment's virtual T."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, virtual=True, ptop=p[-1])
        prof = emd.profile
        # Invert h_sv for temperature: cp T + g z + Lv qs(T) = h_sv, by bisection
        lo, hi = (t - 10 * units.delta_degC).to('K'), (t + 10 * units.delta_degC).to('K')
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            h = mpcalc.moist_static_energy(prof['height'], mid,
                                           mpcalc.saturation_mixing_ratio(p, mid)
                                           / (1 + mpcalc.saturation_mixing_ratio(p, mid)))
            too_warm = h > prof['smse_virtual']
            hi = np.where(too_warm, mid, hi)
            lo = np.where(too_warm, lo, mid)
        rs = mpcalc.saturation_mixing_ratio(p, mid)
        rc = prof['condensate']  # Its weight is included in the threshold
        tv_parcel = mpcalc.virtual_temperature(mid, rs) * (1 + rs) / (1 + rs + rc)
        tv_env = mpcalc.virtual_temperature(t, mpcalc.mixing_ratio_from_specific_humidity(q))
        assert_almost_equal(tv_parcel, tv_env.to('K'), 3)
        # s_v exceeds s; the vapor effect lowers the threshold where nothing condenses
        assert np.all(prof['dse_virtual'] >= prof['dse'])
        dry = prof['condensate'].m == 0
        assert np.all(prof['smse_virtual'][dry] <= prof['smse'][dry])


def test_lcl_matches_mixed_parcel(sounding):
    """Test the diagram's LCL against MetPy's mixed-parcel LCL."""
    p, t, q = sounding
    td = mpcalc.dewpoint_from_specific_humidity(p, q)
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        lcl_p, _ = mpcalc.lcl(*mpcalc.mixed_parcel(p, t, td, depth=50 * units.hPa))
        assert_almost_equal(emd.profile['lcl_pressure'], lcl_p, 0)
        assert emd.profile['lfc_pressure'] <= emd.profile['lcl_pressure']


def test_virtual_off(sounding):
    """Test that virtual=False tests buoyancy with s and h_s and skips the dotted curves."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        artists = emd.plot_profile(p, t, q, virtual=False)
        assert 'dse_virtual' not in artists
        assert emd.profile['buoyancy_threshold'] is emd.profile['smse']
        assert_almost_equal(emd.profile['parcel_subcloud'],
                            np.full(p.size, 1) * emd.profile['parcel_dse'])
        assert len(emd.shade_cin()) == 2


def test_parcel_line_stops_at_top(sounding):
    """Test that the parcel path ends where it stops being buoyant, faint below the LCL."""
    p, t, q = sounding
    t = t + np.interp(p.m, [150, 300, 400, 1000], [12, 12, 0, 0]) * units.delta_degC
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1])
        below, above = emd.plot_parcel()
        # Paths run one level past the last buoyant level, like the entraining parcels
        last_buoyant, end = np.sort(above.get_ydata())[1::-1]
        assert end > p[-1].m
        h = emd.profile['parcel_mse'].m_as('kJ/kg')
        threshold = emd.profile['buoyancy_threshold'].m_as('kJ/kg')
        assert h > np.interp(last_buoyant, p.m[::-1], threshold[::-1])
        assert h <= np.interp(end, p.m[::-1], threshold[::-1])
        assert below.get_ydata().min() == pytest.approx(emd.profile['lcl_pressure'].m)
        assert below.get_color() != above.get_color()


def test_parcel_top_cases():
    """Test the parcel top for buoyant layers, buoyancy to the top, and none."""
    assert _parcel_top(np.array([1, 0, 1, 1, 0, 0], dtype=bool), 1) == (3, True)
    assert _parcel_top(np.array([0, 0, 1, 1], dtype=bool), 1) == (2, True)
    assert _parcel_top(np.array([0, 0, 0, 0], dtype=bool), 1) == (1, False)


def test_parcel_top_skips_thin_gaps():
    """Test that a non-buoyant gap thinner than the minimum depth does not end the path."""
    buoyant = np.array([0, 1, 1, 0, 1, 1, 0, 0], dtype=bool)
    p = np.array([1000., 900., 895., 890., 885., 800., 700., 600.])
    assert _parcel_top(buoyant, 1) == (2, True)
    assert _parcel_top(buoyant, 1, p, 15) == (5, True)
    assert _parcel_top(buoyant, 1, p, 5) == (2, True)


def test_split_path_ends():
    """Test splitting a path when the split lies outside it."""
    h, p = np.array([1., 2., 3.]), np.array([900., 800., 700.])
    below, above = _split_path(h, p, 950.)
    assert below is None and len(above) == 3
    below, above = _split_path(h, p, 600.)
    assert above is None and len(below) == 3
    below, above = _split_path(h, p, 850.)
    assert_almost_equal(below[-1], [1.5, 850.])
    assert_almost_equal(above[0], [1.5, 850.])


@pytest.mark.parametrize('entrain', [True, False])
def test_plot_sounding(sounding, entrain):
    """Test the one-call diagram, with and without entraining parcels."""
    p, t, q = sounding
    wind = np.linspace(0, 20, p.size) * units('m/s')
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        artists = emd.plot_sounding(p, t, q, u=wind, v=wind, entrain=entrain)
        assert (artists['histogram'] is not None) == entrain
        assert (emd.detrainment_pressures is not None) == entrain
        if entrain:
            assert emd.detrainment_pressures.size + emd.never_buoyant_count == 7 * 5


def test_thin_levels():
    """Test barb thinning by pressure interval."""
    p = np.array([1000., 990., 970., 950., 940., 900.])
    assert list(_thin_levels(p, 25)) == [0, 2, 4, 5]


def test_convective_top():
    """Test the convective top: where h_s aloft exceeds the lower-tropospheric maximum h."""
    smse = np.array([365., 345., 335., 330., 332., 340., 351., 360., 380.])
    mse = np.array([348., 340., 325., 320., 318., 320., 322., 325., 330.])
    assert _convective_top(smse, mse) == 6  # Warm surface h_s does not matter
    assert _convective_top(smse, mse, 5) == 7  # Room for the freezing jump
    assert _convective_top(smse[:5], mse[:5]) == 4  # Sounding ends early


def test_profile_clipped_to_convective_top(sounding):
    """Test that the default top drops the stratosphere and ptop overrides it."""
    p, t, q = sounding
    # Add a stratosphere: warming with height above 200 hPa
    p_deep = np.concatenate([p.m, [130, 110, 90, 70, 50]]) * units.hPa
    t_deep = np.concatenate([t.m, t.m[-1] + np.array([4, 10, 18, 28, 40])]) * units.degC
    q_deep = np.concatenate([q.m, np.full(5, q.m[-1])]) * units('kg/kg')
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p_deep, t_deep, q_deep)
        assert emd.profile['pressure'][-1] > 50 * units.hPa
        smse = emd.profile['smse'].m_as('kJ/kg')
        assert min(emd.ax.get_ylim()) < emd.profile['pressure'][-2].m
        assert emd.ax.get_xlim()[1] < smse.max() + 15
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p_deep, t_deep, q_deep, ptop=50 * units.hPa)
        assert min(emd.ax.get_ylim()) == 50
        assert emd.ax.get_xlim()[1] >= emd.profile['smse'].m_as('kJ/kg').max()


def test_entraining_parcel_colors_and_single_undilute(sounding):
    """Test that only the mean parcel is undilute, and colors go dark to light by rate."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        rates = np.array([0, 0.5, 2]) / units.km
        detrained = emd.plot_entraining_parcels(rates, ensemble_size=5)
        # One undilute line is drawn, but all its members count in the histogram
        assert detrained.size + emd.never_buoyant_count == 3 * 5
        drawn = sum(len(c.get_segments()) for c in emd.ax.collections[-2:])
        assert drawn <= 2 * (1 + 2 * 5)
        assert len(emd.ax.collections[-1].get_segments()) == 1 + 2 * 5
    colors = _rate_colors(np.array([2., 0., 0.5]))
    brightness = [sum(c[:3]) for c in colors]
    assert brightness[1] < brightness[2] < brightness[0]


def test_detrainment_histogram_never_buoyant_spike(sounding):
    """Test that never-buoyant parcels make a spike at the LCL, in percent of all."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        hist_ax = emd.plot_detrainment_histogram([500, 300] * units.hPa, never_buoyant=2)
        widths = [patch.get_width() for patch in hist_ax.patches]
        assert sum(widths) == pytest.approx(100)
        spike = hist_ax.patches[-1]
        assert spike.get_width() == pytest.approx(50)
        assert spike.get_y() + spike.get_height() / 2 == pytest.approx(
            emd.profile['lcl_pressure'].m)


def test_detrainment_histogram_keeps_parcels_near_top(sounding):
    """Test that parcels detraining above the old fixed bins are counted, not dropped."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1])
        hist_ax = emd.plot_detrainment_histogram([500, 300, 140] * units.hPa)
        widths = np.array([patch.get_width() for patch in hist_ax.patches])
        centers = np.array([patch.get_y() + patch.get_height() / 2
                            for patch in hist_ax.patches])
        assert widths.sum() == pytest.approx(100)
        assert widths[np.argmin(centers)] == pytest.approx(100 / 3)


def test_plot_lcl(sounding):
    """Test the LCL line."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        line, label = emd.plot_lcl()
        assert line.get_ydata()[0] == pytest.approx(emd.profile['lcl_pressure'].m)
        assert label.get_text() == 'LCL'


def test_plot_parcel_source(sounding):
    """Test that the source box spans the mixed layer and contains the parcel's h."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, mixed_layer_depth=80 * units.hPa)
        xy = emd.plot_parcel_source().get_xy()
        assert xy[:, 1].max() == pytest.approx(p[0].m)
        assert xy[:, 1].min() == pytest.approx(p[0].m - 80)
        center = 0.5 * (xy[:, 0].min() + xy[:, 0].max())
        assert center == pytest.approx(emd.profile['parcel_mse'].m)
        layer = emd.profile['pressure'].m >= p[0].m - 80
        assert np.all(xy[:, 0].min() <= emd.profile['mse'].m[layer])
        assert np.all(emd.profile['mse'].m[layer] <= xy[:, 0].max())


def test_freezing_jump(sounding):
    """Test the h jump of Lf qc at the 0 degC level, and turning it off."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1])
        prof = emd.profile
        freezing_p = prof['freezing_pressure']
        assert_almost_equal(np.interp(freezing_p.m, p.m[::-1], t.m[::-1]), 0, 3)
        # Plenty condenses by the freezing level here, so the cap applies
        assert_almost_equal(prof['freezing_jump'], (Lf * units('1 g/kg')).to('kJ/kg'), 6)
        path = prof['parcel_path'] - prof['parcel_mse']
        k = prof['freezing_index']
        assert np.all(path[:k].m == 0)
        assert_almost_equal(path[k:], np.full(p.size - k, 1) * prof['freezing_jump'])
        # The drawn path has a horizontal step at the freezing level
        _, above = emd.plot_parcel()
        steps = np.isclose(above.get_ydata(), freezing_p.m)
        assert np.count_nonzero(steps) == 2
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1], max_condensate=0 * units('g/kg'))
        assert emd.profile['freezing_jump'].m == 0


def test_condensate_loading_raises_threshold(sounding):
    """Test that carrying condensate makes the virtual buoyancy threshold higher."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1], virtual=True)
        loaded = emd.profile['smse_virtual']
        emd.plot_profile(p, t, q, ptop=p[-1], virtual=True, max_condensate=0 * units('g/kg'))
        unloaded = emd.profile['smse_virtual']
        cloudy = emd.profile['pressure'] < emd.profile['lcl_pressure'] - 100 * units.hPa
        assert np.all(loaded[cloudy] > unloaded[cloudy])


def test_displacement_whiskers_on_smse_only(sounding):
    """Test that whiskers default to h_s only, labeled for the legend."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        whiskers = emd.plot_displacement_whiskers()
        assert whiskers.get_label() == r'$\pm$10 hPa adiabatic'
        n = len(whiskers.get_segments())
        assert len(emd.plot_displacement_whiskers(all_curves=True).get_segments()) == 3 * n


def test_whiskers_outside_data_stay_out_of_legend(sounding):
    """Test that whiskers with no levels in the data do not break the legend."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        whiskers = emd.plot_displacement_whiskers(units.Quantity([1050.], 'hPa'))
        assert not whiskers.get_segments()
        assert whiskers.get_label() == '_nolegend_'
        emd.ax.legend()


def test_default_top_not_below_free_troposphere(sounding):
    """Test that a trade inversion does not clip the default plot to the boundary layer."""
    p, t, q = sounding
    t = t.copy()
    # Cool moist boundary layer under a 12 K inversion at 900 hPa, dry above
    t[p > 900 * units.hPa] -= 6 * units.delta_degC
    t[p <= 900 * units.hPa] += 6 * units.delta_degC
    q = np.where(p > 900 * units.hPa, q, 0.1 * q)
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        assert emd.profile['pressure'][-1] <= 500 * units.hPa


def test_adiabat_ruling_tangent_to_whiskers(sounding):
    """Test that the ruling line for a level's s meets its h_s along the whisker."""
    p, t, q = sounding
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q, ptop=p[-1])
        prof = emd.profile
        i = 20
        line = emd.plot_adiabat_ruling(prof['dse'][i:i + 1]).get_segments()[0]
        assert line[i, 0] == pytest.approx(prof['smse'][i].m_as('kJ/kg'))
        whisker = emd.plot_displacement_whiskers(prof['pressure'][i:i + 1],
                                                 displacement=1 * units.hPa).get_segments()[0]
        whisker_slope = np.diff(whisker[:, 0]) / np.diff(whisker[:, 1])
        line_slope = np.gradient(line[:, 0], line[:, 1])[i]
        assert whisker_slope[0] == pytest.approx(line_slope, rel=0.05)
        emd.plot_adiabat_ruling()  # Again, to hit removal
        assert len(emd.adiabat_ruling.get_segments()) > 5


def test_never_buoyant_spike_at_top_of_short_paths(sounding):
    """Test that the never-buoyant spike sits where those parcels' paths end."""
    p, t, q = sounding
    t = t + np.interp(p.m, [300, 400, 920, 940], [0, 8, 8, 0]) * units.delta_degC  # A cap
    with autoclose_figure() as fig:
        emd = EnergyMassDiagram(fig)
        emd.plot_profile(p, t, q)
        # Strong entrainment, so some parcels are never buoyant
        emd.plot_entraining_parcels(np.array([0, 4, 8]) / units.km)
        assert emd.never_buoyant_count > 0
        top = emd.never_buoyant_top
        assert top < emd.profile['lcl_pressure']
        spike = emd.plot_detrainment_histogram().patches[-1]
        assert spike.get_y() + spike.get_height() / 2 == pytest.approx(top.m)
