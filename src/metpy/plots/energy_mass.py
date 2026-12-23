# Copyright (c) 2026 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Make energy-mass diagrams of atmospheric soundings.

An energy-mass diagram plots specific static energies (dry static energy :math:`s`, moist
static energy :math:`h`, and saturation moist static energy :math:`h_s`) on the x-axis
against pressure on a linear y-axis. Because pressure is proportional to the mass of the
overlying air, areas on the diagram are energies per unit area, and adiabatic, undilute
parcel ascent is a vertical line of constant :math:`h`.

The design descends from the ``MSEplots`` package of Wei-Ming Tsai and Brian Mapes
(https://github.com/weiming9115/MSEplots).
"""

from matplotlib import colormaps
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.transforms as transforms
import numpy as np
from scipy.stats import norm

from ..calc import (dry_static_energy, mixed_layer, mixing_ratio_from_specific_humidity,
                    moist_static_energy, saturation_mixing_ratio,
                    specific_humidity_from_mixing_ratio, virtual_temperature)
from ..calc.tools import _delete_masked_points
from ..constants import Cp_d, g, Lf, Lv, Rd
from ..package_tools import Exporter
from ..units import is_quantity, units

exporter = Exporter(globals())


def _as_magnitude(value, unit):
    """Return the magnitude of ``value`` in ``unit``; plain numbers are assumed in it."""
    if is_quantity(value):
        return value.m_as(unit)
    return np.asarray(value, dtype=float)


def _hydrostatic_height(pressure, temperature, specific_humidity, surface_height):
    """Integrate the hypsometric equation upward from the first level, using virtual T."""
    tv = virtual_temperature(
        temperature, mixing_ratio_from_specific_humidity(specific_humidity)).m_as('K')
    tv_layer = units.Quantity(0.5 * (tv[1:] + tv[:-1]), 'K')
    dlnp = -np.diff(np.log(pressure.m_as('Pa')))
    dz = (Rd * tv_layer / g).m_as('m') * dlnp
    return surface_height.to('m') + units.Quantity(np.concatenate([[0.], np.cumsum(dz)]),
                                                   'm')


def _saturation_specific_humidity(pressure, temperature):
    """Saturation specific humidity over liquid water."""
    return specific_humidity_from_mixing_ratio(saturation_mixing_ratio(pressure, temperature))


def _gaussian_representatives(spread, count):
    """Return ``count`` evenly spaced quantiles of a zero-mean normal distribution."""
    return spread * norm.ppf((np.arange(count) + 0.5) / count)


def _virtual_dry_static_energy(height, temperature, specific_humidity):
    """Dry static energy computed with virtual temperature, cp Tv + g z."""
    tv = virtual_temperature(temperature,
                             mixing_ratio_from_specific_humidity(specific_humidity))
    return (Cp_d * tv + g * height).to('kJ/kg')


def _virtual_saturation_mse(pressure, temperature, specific_humidity, height,
                            condensate=0):
    """Moist static energy a saturated parcel needs to match the environment's Tv.

    Solves Trho(T*) = Tv_env for T* by Newton iteration, where the parcel's density
    temperature Trho = T (1 + rs / epsilon) / (1 + rs + rc) includes the weight of its
    condensate mixing ratio rc, then returns h(T*) = cp T* + g z + Lv qs(p, T*). A saturated
    parcel carrying that condensate is buoyant exactly where its h exceeds this.
    """
    tv_env = virtual_temperature(
        temperature, mixing_ratio_from_specific_humidity(specific_humidity)).m_as('K')
    rc = np.asarray(condensate, dtype=float)

    def excess(t):
        t = units.Quantity(t, 'K')
        rs = saturation_mixing_ratio(pressure, t).m_as('dimensionless')
        tv = virtual_temperature(t, rs).m_as('K')
        return tv * (1 + rs) / (1 + rs + rc) - tv_env

    t = temperature.m_as('K').copy()
    for _ in range(8):
        f = excess(t)
        t = t - f * 0.01 / (excess(t + 0.01) - f)
    t = units.Quantity(t, 'K')
    return moist_static_energy(height, t, _saturation_specific_humidity(pressure, t))


def _saturated_parcel_temperature(mse, height, pressure, first_guess):
    """Temperature of a saturated parcel with moist static energy ``mse``, by Newton."""
    target = np.broadcast_to(mse.m_as('J/kg'), pressure.shape)

    def excess(t):
        t = units.Quantity(t, 'K')
        return (moist_static_energy(height, t, _saturation_specific_humidity(pressure, t))
                .m_as('J/kg') - target)

    t = first_guess.m_as('K').copy()
    for _ in range(10):
        f = excess(t)
        t = t - f * 0.01 / (excess(t + 0.01) - f)
    return units.Quantity(t, 'K')


def _freezing_step(energy, pressure, index, step_pressure, jump):
    """Insert a sharp step of ``jump`` at ``step_pressure``, between levels index-1 and index.

    ``energy`` already includes the jump from ``index`` upward.
    """
    if not jump or index is None or not 0 < index < len(energy):
        return energy, pressure
    before = np.interp(step_pressure, [pressure[index], pressure[index - 1]],
                       [energy[index] - jump, energy[index - 1]])
    return (np.concatenate([energy[:index], [before, before + jump], energy[index:]]),
            np.concatenate([pressure[:index], [step_pressure] * 2, pressure[index:]]))


def _crossing(pressure, values, start):
    """Find the first level at or above ``start`` where ``values`` turns positive.

    Returns the index of that level and the pressure of the crossing, interpolated from the
    level below; or (None, None) if there is none.
    """
    hits = np.nonzero(values[start:] > 0)[0]
    if not hits.size:
        return None, None
    k = hits[0] + start
    if k == 0 or values[k - 1] > 0:
        return k, pressure[k]
    frac = -values[k - 1] / (values[k] - values[k - 1])
    return k, pressure[k - 1] + frac * (pressure[k] - pressure[k - 1])


def _parcel_top(buoyant, first, pressure=None, min_gap=0):
    """Find where a parcel's path ends, and whether it detrains there.

    The top is the first buoyant level at or above ``first`` whose next level up is not
    buoyant. A parcel buoyant to the top of the data ends there; one never buoyant ends at
    ``first`` and does not detrain. Given ``pressure``, a non-buoyant gap is skipped if the
    parcel is buoyant again less than ``min_gap`` (in the units of ``pressure``) above its
    last buoyant level, so noise in finely sampled soundings does not end the path.
    """
    start = first
    while True:
        tops = np.nonzero(buoyant[start:-1] & ~buoyant[start + 1:])[0] + start
        if not tops.size:
            break
        top = tops[0]
        again = np.nonzero(buoyant[top + 1:])[0] + top + 1
        if (pressure is None or not again.size
                or pressure[top] - pressure[again[0]] >= min_gap):
            return top, True
        start = again[0]
    if buoyant[-1]:
        return len(buoyant) - 2, True
    return first, False


def _convective_top(smse, mse, margin=0):
    """Find the index of the level above which no lower-tropospheric parcel can rise.

    No parcel from below the mid-tropospheric minimum of h_s carries more moist static
    energy than the largest environmental h there, plus ``margin`` (the freezing jump).
    So no such parcel is buoyant beyond the first level above the minimum where h_s
    exceeds that value. Using h rather than h_s keeps a superheated surface point from
    lifting the top into the stratosphere. If the data end first, the top is the last
    level.
    """
    lowest = int(np.argmin(smse))
    above = np.nonzero(smse[lowest:] >= mse[:lowest + 1].max() + margin)[0]
    return lowest + above[0] if above.size else len(smse) - 1


def _rate_colors(rates, darkest=0.95, lightest=0.45):
    """Greens from dark (smallest rate) to light (largest rate)."""
    rank = np.argsort(np.argsort(rates))
    shade = np.linspace(darkest, lightest, len(rates)) if len(rates) > 1 else [darkest]
    return [colormaps['Greens'](shade[r]) for r in rank]


PARCEL_GREEN = colormaps['Greens'](0.95)

# Non-buoyant layers thinner than this (hPa) do not end a parcel's path
MIN_INHIBITION_DEPTH = 10

# The default plot top is never lower (higher pressure) than this (hPa)
MIN_DEFAULT_TOP = 500


def _thin_levels(pressure, spacing):
    """Choose levels, from the first upward, at least ``spacing`` apart in pressure."""
    keep = [0]
    for i in range(1, len(pressure)):
        if pressure[keep[-1]] - pressure[i] >= spacing:
            keep.append(i)
    return np.array(keep)


def _faded(color, fraction):
    """Blend ``color`` toward white, keeping ``fraction`` of it; opaque, so no stacking."""
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(1 - fraction * (1 - rgb))


def _split_path(energy, pressure, split):
    """Split an upward path at pressure ``split``; both parts share the split point."""
    k = np.count_nonzero(pressure > split)
    path = np.column_stack((energy, pressure))
    if k == 0:
        return None, path
    if k == len(pressure):
        return path, None
    at_split = np.interp(split, [pressure[k], pressure[k - 1]], [energy[k], energy[k - 1]])
    return (np.vstack((path[:k], [at_split, split])),
            np.vstack(([at_split, split], path[k:])))


@exporter.export
class EnergyMassDiagram:
    r"""Make energy-mass diagrams of soundings.

    The x-axis is specific static energy (kJ/kg) and the y-axis is pressure (hPa), linear
    and increasing downward, so that equal vertical distances hold equal masses of air.
    On these axes:

    * a parcel lifted without mixing conserves moist static energy :math:`h`, so its path
      is a vertical line;
    * below its lifting condensation level (LCL) the parcel also conserves dry static
      energy :math:`s`, and it is buoyant where its virtual dry static energy
      :math:`s_v = c_p T_v + g z` exceeds the environment's (dotted black);
    * above the LCL the parcel is buoyant where its :math:`h` exceeds :math:`h_{s,v}`
      (dotted red), the saturation moist static energy it would need to match the
      environment's virtual temperature. This lies within a few kJ/kg of the
      environmental :math:`h_s` (solid red);
    * an entraining parcel's :math:`h` relaxes toward the environmental :math:`h`, so
      entrainment bends its path toward the blue :math:`h` curve;
    * a box of width :math:`\Delta h` and height :math:`\Delta p` holds an energy of
      :math:`\Delta h \Delta p / g` per unit area, so heating rates and surface fluxes can
      be drawn to the same scale as the sounding itself.

    Typical use is to call :meth:`plot_profile` once, then add layers (relative humidity
    lines, the parcel, CAPE shading, entraining parcels, wind barbs...) that reuse that
    profile. As with `SkewT`, nothing is shown until you call ``plt.show()`` (or the
    notebook displays the figure), and limits and labels can be changed at any time
    through the ``ax`` attribute.

    Attributes
    ----------
    ax : `matplotlib.axes.Axes`
        The underlying Axes instance, which can be used for calling additional
        plot functions (e.g. `axvline`)
    profile : dict or None
        The quantities computed by the latest call to :meth:`plot_profile`

    Notes
    -----
    For a summary of why a skew-T log-p diagram can be hard to read, see
    https://xkcd.com/3032/.

    """

    def __init__(self, fig=None, subplot=None, rect=None):
        r"""Create an energy-mass diagram.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, optional
            Source figure to use for plotting. If none is given, a new
            :class:`matplotlib.figure.Figure` instance will be created.
        subplot : tuple[int, int, int] or `matplotlib.gridspec.SubplotSpec` instance, optional
            Controls the size/position of the created subplot. If subplot is a tuple, it
            should conform to the specification used for
            :meth:`matplotlib.figure.Figure.add_subplot`.
        rect : tuple[float, float, float, float], optional
            Rectangle (left, bottom, width, height) in which to place the axes.

        """
        if fig is None:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(10, 8))
        self._fig = fig

        if rect and subplot:
            raise ValueError("Specify only one of `rect' and `subplot', but not both")
        elif rect:
            self.ax = fig.add_axes(rect)
        else:
            if subplot is not None:
                try:
                    len(subplot)
                except TypeError:
                    subplot = (subplot,)
            else:
                subplot = (1, 1, 1)
            self.ax = fig.add_subplot(*subplot)

        # Placeholder energy range until a profile is plotted; see fit_energy_limits()
        self.ax.set_xlim(280, 390)
        self.ax.set_ylim(1030, 100)
        self.ax.set_xlabel(r'Specific static energy $s$, $h$, $h_s$ (kJ kg$^{-1}$)')
        self.ax.set_ylabel('Pressure (hPa)')
        self.ax.grid(True, alpha=0.3)

        self.profile = None
        self._profiles = []
        self.relative_humidity_lines = None
        self.adiabat_ruling = None
        self.detrainment_pressures = None
        self.never_buoyant_count = 0
        self.never_buoyant_top = None

    def _require_profile(self):
        if self.profile is None:
            raise ValueError('Call plot_profile() before adding layers that use the profile.')
        return self.profile

    def plot(self, pressure, energy, *args, **kwargs):
        r"""Plot any energy profile against pressure.

        Parameters
        ----------
        pressure : array-like
            Pressure values; plain numbers are taken as hPa
        energy : array-like
            Specific energy values; plain numbers are taken as kJ/kg
        args
            Other positional arguments to pass to :func:`~matplotlib.pyplot.plot`
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.plot`

        Returns
        -------
        list[matplotlib.lines.Line2D]
            lines plotted

        """
        energy, pressure = _delete_masked_points(energy, pressure)
        return self.ax.plot(_as_magnitude(energy, 'kJ/kg'), _as_magnitude(pressure, 'hPa'),
                            *args, **kwargs)

    def plot_sounding(self, pressure, temperature, specific_humidity, height=None, u=None,
                      v=None, *, entrain=True, parcel_h_std=None, ensemble_size=7,
                      entrainment_rates=None, mixed_layer_depth=None, ptop=None,
                      max_condensate=None, virtual=False, shade_buoyancy=False, whiskers=True,
                      ruling=False, barb_spacing=None):
        r"""Draw the standard energy-mass diagram of a sounding in one call.

        This draws the profiles (:meth:`plot_profile`), relative humidity lines, the
        lifted parcel and its source layer, a line at its LCL, adiabatic displacement
        whiskers on :math:`h_s`, and wind barbs if winds are given. With
        ``entrain=True`` it adds an ensemble of entraining parcels and the distribution of
        their detrainment levels.
        Buoyancy is left for the eye to judge from where the curves cross, unless
        ``shade_buoyancy=True``. For other combinations, call those methods directly.

        Parameters
        ----------
        pressure : `pint.Quantity`
            Pressure, ordered from the surface upward
        temperature : `pint.Quantity`
            Temperature at each pressure
        specific_humidity : `pint.Quantity`
            Specific humidity at each pressure
        height : `pint.Quantity`, optional
            Geopotential height at each pressure. If not given, it is integrated
            hydrostatically from 0 m.
        u, v : `pint.Quantity`, optional
            Wind components at each pressure, for wind barbs
        entrain : bool, optional
            Add the entraining parcel ensemble and detrainment histogram. Defaults to True.
        parcel_h_std, ensemble_size, entrainment_rates
            Passed to :meth:`plot_entraining_parcels`
        mixed_layer_depth, ptop, max_condensate, virtual
            Passed to :meth:`plot_profile`
        shade_buoyancy : bool, optional
            Shade the parcel's positive (:meth:`shade_cape`) and negative
            (:meth:`shade_cin`) buoyancy. Defaults to False.
        whiskers : bool, optional
            Draw adiabatic displacement whiskers on :math:`h_s`
            (:meth:`plot_displacement_whiskers`). Defaults to True.
        ruling : bool, optional
            Rule the diagram with :math:`h_s` along dry adiabats
            (:meth:`plot_adiabat_ruling`). Defaults to False.
        barb_spacing : `pint.Quantity`, optional
            Minimum pressure interval between wind barbs. Defaults to 50 hPa.

        Returns
        -------
        dict
            The profile artists from :meth:`plot_profile`, plus ``'histogram'``, the
            detrainment panel (or None)

        """
        artists = self.plot_profile(pressure, temperature, specific_humidity, height,
                                    mixed_layer_depth=mixed_layer_depth, ptop=ptop,
                                    max_condensate=max_condensate, virtual=virtual)
        self.plot_relative_humidity_lines()
        artists['histogram'] = None
        if entrain:
            self.plot_entraining_parcels(entrainment_rates, parcel_h_std, ensemble_size)
            artists['histogram'] = self.plot_detrainment_histogram()
        self.plot_parcel_source()
        self.plot_parcel()
        if shade_buoyancy:
            self.shade_cape()
            self.shade_cin()
        self.plot_lcl()
        if whiskers:
            self.plot_displacement_whiskers()
        if ruling:
            self.plot_adiabat_ruling()
        if u is not None and v is not None:
            if barb_spacing is None:
                barb_spacing = units.Quantity(50, 'hPa')
            p = pressure.m_as('hPa')
            keep = _thin_levels(p, barb_spacing.m_as('hPa'))
            keep = keep[p[keep] >= min(self.ax.get_ylim())]
            self.plot_barbs(pressure[keep], u[keep], v[keep],
                            plot_units='knots' if hasattr(u, 'units') else None)
        self.ax.legend(loc='center left')
        return artists

    def plot_profile(self, pressure, temperature, specific_humidity, height=None, *,
                     surface_height=None, mixed_layer_depth=None, ptop=None,
                     max_condensate=None, virtual=False, shade_moisture=True,
                     fit_xlim=True, fit_ylim=True, linewidth=2, **kwargs):
        r"""Compute and plot the dry, moist, and saturation moist static energy profiles.

        The profile is kept (as the ``profile`` attribute) so that later layers can use it.
        It includes the lifted parcel, whose :math:`s` and :math:`q` (so also :math:`h`)
        are mass-weighted means over the lowest ``mixed_layer_depth``, and that parcel's
        lifting condensation level (LCL) and level of free convection (LFC).

        By default the sounding is cut off at its convective top (see ``ptop``), so that
        stratospheric values do not stretch the energy axis.

        Parameters
        ----------
        pressure : `pint.Quantity`
            Pressure, ordered from the surface upward
        temperature : `pint.Quantity`
            Temperature at each pressure
        specific_humidity : `pint.Quantity`
            Specific humidity at each pressure
        height : `pint.Quantity`, optional
            Geopotential height at each pressure. If not given, it is integrated
            hydrostatically from ``surface_height``.
        surface_height : `pint.Quantity`, optional
            Height of the first level, used only when ``height`` is not given.
            Defaults to 0 m.
        mixed_layer_depth : `pint.Quantity`, optional
            Depth of the surface layer averaged to make the lifted parcel. Defaults to
            50 hPa.
        ptop : `pint.Quantity`, optional
            Top of the plotted sounding; data above it are dropped. Defaults to the
            convective top: the first level above the mid-tropospheric minimum of
            :math:`h_s` where :math:`h_s` exceeds the largest :math:`h` below that
            minimum, plus the freezing jump, but no lower than 500 hPa.
            No parcel from the lower troposphere can be buoyant above that level. A
            sounding that ends lower simply ends.
        max_condensate : `pint.Quantity`, optional
            Most condensate a rising parcel carries; any more precipitates. At the
            environment's 0 degC level this condensate freezes, and every parcel's
            :math:`h` jumps by :math:`L_f q_c`, which marks that level with a sharp step.
            (Real supercooled water does not freeze all at once.) Zero turns this off.
            Defaults to 1 g/kg.
        virtual : bool, optional
            Include virtual effects in parcel buoyancy, and draw the curves that test it:
            :math:`s_v` (dotted black) and :math:`h_{s,v}` (dotted red). Above the LCL these
            include the weight of the parcel's condensate. Defaults to False.
        shade_moisture : bool, optional
            Shade the latent energy :math:`L_v q` between :math:`s` and :math:`h`.
            Defaults to True.
        fit_xlim : bool, optional
            Fit the energy axis to the profiles plotted so far, with
            :meth:`fit_energy_limits`. Defaults to True.
        fit_ylim : bool, optional
            Fit the pressure axis to the surface and top of the profiles plotted so far.
            Defaults to True.
        linewidth : float, optional
            Width of the three profile lines. Defaults to 2.
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.plot`

        Returns
        -------
        dict
            The plotted artists, keyed ``'dse'``, ``'mse'``, ``'smse'``, and if drawn
            ``'dse_virtual'``, ``'smse_virtual'``, and ``'moisture'``

        """
        if height is None:
            if surface_height is None:
                surface_height = units.Quantity(0., 'm')
            height = _hydrostatic_height(pressure, temperature, specific_humidity,
                                         surface_height)
        if mixed_layer_depth is None:
            mixed_layer_depth = units.Quantity(50, 'hPa')
        if max_condensate is None:
            max_condensate = units.Quantity(1, 'g/kg')

        p = pressure.m_as('hPa')
        if ptop is None:
            top = _convective_top(
                moist_static_energy(height, temperature, _saturation_specific_humidity(
                    pressure, temperature)).m_as('kJ/kg'),
                moist_static_energy(height, temperature, specific_humidity).m_as('kJ/kg'),
                (Lf * max_condensate).m_as('kJ/kg'))
            # Under a strong trade inversion the convective top is just above it; show
            # the free troposphere anyway.
            top = min(max(top, int(np.searchsorted(-p, -MIN_DEFAULT_TOP))), len(p) - 1)
            plot_top = 10 * np.floor(p[top] / 10) - 10
            keep = slice(0, top + 2)
        else:
            plot_top = ptop.m_as('hPa')
            keep = p >= plot_top
        pressure, temperature = pressure[keep], temperature[keep]
        specific_humidity, height = specific_humidity[keep], height[keep]

        self.profile = prof = self._compute_profile(pressure, temperature,
                                                    specific_humidity, height,
                                                    mixed_layer_depth, virtual,
                                                    max_condensate)
        prof['plot_top'] = units.Quantity(max(plot_top, 0), 'hPa')
        self._profiles.append(prof)
        if fit_ylim:
            bottom = max(other['pressure'][0].m_as('hPa') for other in self._profiles)
            top = min(other['plot_top'].m_as('hPa') for other in self._profiles)
            self.ax.set_ylim(10 * np.ceil(bottom / 10) + 10, top)
        if virtual:
            self.ax.set_xlabel(r'Specific static energy $s$, $s_v$, $h$, $h_s$ '
                               r'(kJ kg$^{-1}$)')

        kwargs.setdefault('linewidth', linewidth)
        thin = {**kwargs, 'linewidth': 0.6 * kwargs['linewidth']}
        artists = {'dse': self.plot(pressure, prof['dse'], color='k', label='$s$',
                                    **kwargs)[0]}
        if virtual:
            artists['dse_virtual'] = self.plot(pressure, prof['dse_virtual'], color='k',
                                               linestyle=':', label='$s_v$', **thin)[0]
        artists['mse'] = self.plot(pressure, prof['mse'], color='b', label='$h$',
                                   **kwargs)[0]
        artists['smse'] = self.plot(pressure, prof['smse'], color='r', label='$h_s$',
                                    **kwargs)[0]
        if virtual:
            artists['smse_virtual'] = self.plot(pressure, prof['smse_virtual'], color='r',
                                                linestyle=':', label='$h_{s,v}$',
                                                **thin)[0]
        if shade_moisture:
            artists['moisture'] = self.ax.fill_betweenx(
                pressure.m_as('hPa'), prof['dse'].m_as('kJ/kg'), prof['mse'].m_as('kJ/kg'),
                color='deepskyblue', alpha=0.5, linewidth=0)
        if fit_xlim:
            self.fit_energy_limits()
        return artists

    @staticmethod
    def _compute_profile(pressure, temperature, specific_humidity, height,
                         mixed_layer_depth, virtual, max_condensate):
        """Compute the environment's energies, and the lifted parcel's LCL and LFC."""
        sat_q = _saturation_specific_humidity(pressure, temperature)
        dse = dry_static_energy(height, temperature)
        mse = moist_static_energy(height, temperature, specific_humidity)
        smse = moist_static_energy(height, temperature, sat_q)
        parcel_dse, parcel_q = mixed_layer(pressure, dse, specific_humidity,
                                           depth=mixed_layer_depth)
        parcel_mse = (parcel_dse + Lv * parcel_q).to('kJ/kg')

        # Below the LCL the parcel conserves s and q, which fixes its temperature
        parcel_t = ((parcel_dse - g * height) / Cp_d).to('K')
        deficit = (_saturation_specific_humidity(pressure, parcel_t)
                   - parcel_q).m_as('dimensionless')
        p = pressure.m_as('hPa')
        lcl_index, lcl_p = _crossing(p, -deficit, 0)
        if lcl_index is None:  # Never saturates within the data
            lcl_index, lcl_p = len(p) - 1, p[-1]

        # Condensate the undilute parcel carries above its LCL, capped at max_condensate;
        # any more is taken to precipitate out
        parcel_t_sat = _saturated_parcel_temperature(parcel_mse, height, pressure,
                                                     temperature)
        condensate = np.clip(
            (parcel_q - _saturation_specific_humidity(pressure, parcel_t_sat))
            .m_as('dimensionless'), 0, max_condensate.m_as('dimensionless'))
        condensate[p > lcl_p] = 0

        # The condensate freezes at the environment's 0 degC level, raising parcel h
        freezing_index, freezing_p = _crossing(p, -temperature.m_as('degC'), 0)
        if freezing_index in (None, 0):  # No freezing level above the surface
            freezing_index = freezing_p = None
            jump = units.Quantity(0., 'kJ/kg')
        else:
            jump = (Lf * np.interp(freezing_p, p[::-1], condensate[::-1])).to('kJ/kg')
        above_freezing = (np.arange(len(p)) >= freezing_index if freezing_index is not None
                          else np.zeros(len(p), dtype=bool))
        parcel_path = parcel_mse + jump * above_freezing

        if virtual:
            dse_virtual = _virtual_dry_static_energy(height, temperature, specific_humidity)
            smse_virtual = _virtual_saturation_mse(pressure, temperature, specific_humidity,
                                                   height, condensate)
            parcel_subcloud = _virtual_dry_static_energy(height, parcel_t,
                                                         np.full(len(p), parcel_q.m))
            subcloud_reference, threshold = dse_virtual, smse_virtual
        else:
            dse_virtual = smse_virtual = None
            parcel_subcloud = np.full(len(p), parcel_dse.m_as('kJ/kg')) * units('kJ/kg')
            subcloud_reference, threshold = dse, smse

        lfc_index, lfc_p = _crossing(p, (parcel_path - threshold).m_as('kJ/kg'), lcl_index)
        return {
            'pressure': pressure,
            'temperature': temperature,
            'specific_humidity': specific_humidity,
            'saturation_specific_humidity': sat_q,
            'height': height,
            'dse': dse,
            'dse_virtual': dse_virtual,
            'mse': mse,
            'smse': smse,
            'smse_virtual': smse_virtual,
            'virtual': virtual,
            # What the parcel is compared with, below and above the LCL
            'subcloud_reference': subcloud_reference,
            'buoyancy_threshold': threshold,
            'parcel_mse': parcel_mse,
            # The undilute parcel's h at each level, including the freezing jump
            'parcel_path': parcel_path,
            'condensate': units.Quantity(condensate, 'kg/kg'),
            'freezing_pressure': (None if freezing_p is None
                                  else units.Quantity(freezing_p, 'hPa')),
            'freezing_index': freezing_index,
            'freezing_jump': jump,
            'parcel_dse': parcel_dse,
            'parcel_specific_humidity': parcel_q,
            'parcel_subcloud': parcel_subcloud,
            # Index of the first level at or above the top of the mixed layer
            'mixed_layer_top': int(np.argmax(pressure <= pressure[0] - mixed_layer_depth)),
            'mixed_layer_depth': mixed_layer_depth,
            'lcl_pressure': units.Quantity(lcl_p, 'hPa'),
            'lcl_index': lcl_index,
            'lfc_pressure': None if lfc_p is None else units.Quantity(lfc_p, 'hPa'),
            'lfc_index': lfc_index,
        }

    def fit_energy_limits(self, pad=None, step=None):
        r"""Fit the energy (x) axis to the profiles plotted so far.

        Uses only the part of each profile inside the current pressure (y) limits, so call
        it again after changing those to refit.

        Parameters
        ----------
        pad : `pint.Quantity`, optional
            Space to leave beyond the lowest :math:`s` and highest :math:`h_s` or parcel
            :math:`h`. Defaults to 5 kJ/kg.
        step : `pint.Quantity`, optional
            The limits are rounded outward to a multiple of this. Defaults to 10 kJ/kg.

        Returns
        -------
        tuple[float, float]
            The new limits, in kJ/kg

        """
        if not self._profiles:
            return self.ax.get_xlim()
        pad = 5. if pad is None else pad.m_as('kJ/kg')
        step = 10. if step is None else step.m_as('kJ/kg')

        top = min(self.ax.get_ylim())
        lows, highs = [], []
        for prof in self._profiles:
            visible = prof['pressure'].m_as('hPa') >= top
            lows.append(prof['dse'].m_as('kJ/kg')[visible].min())
            highs.append(max(prof['smse'].m_as('kJ/kg')[visible].max(),
                             prof['parcel_path'].m_as('kJ/kg').max()))
        left = step * np.floor((min(lows) - pad) / step)
        right = step * np.ceil((max(highs) + pad) / step)
        return self.ax.set_xlim(left, right)

    def plot_barbs(self, pressure, u, v, c=None, xloc=1.0, x_clip_radius=0.1,
                   y_clip_radius=0.08, **kwargs):
        r"""Plot wind barbs.

        Adds wind barbs in a vertical line, located as a function of pressure, exactly as
        :meth:`SkewT.plot_barbs` does.

        Parameters
        ----------
        pressure : array-like
            pressure values
        u : array-like
            U (East-West) component of wind
        v : array-like
            V (North-South) component of wind
        c : array-like, optional
            An optional array used to map colors to the barbs
        xloc : float, optional
            Position for the barbs, in normalized axes coordinates, where 0.0
            denotes far left and 1.0 denotes far right. Defaults to far right.
        x_clip_radius : float, optional
            Space, in normalized axes coordinates, to leave before clipping
            wind barbs in the x-direction. Defaults to 0.1.
        y_clip_radius : float, optional
            Space, in normalized axes coordinates, to leave above/below plot
            before clipping wind barbs in the y-direction. Defaults to 0.08.
        plot_units: `pint.Unit`
            Units to plot in (performing conversion if necessary). Defaults to given units.
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.barbs`

        Returns
        -------
        matplotlib.quiver.Barbs
            instance created

        See Also
        --------
        :func:`matplotlib.pyplot.barbs`

        """
        plotting_units = kwargs.pop('plot_units', None)
        if plotting_units:
            if hasattr(u, 'units') and hasattr(v, 'units'):
                u = u.to(plotting_units)
                v = v.to(plotting_units)
            else:
                raise ValueError('To convert to plotting units, units must be attached to '
                                 'u and v wind components.')

        u = getattr(u, 'magnitude', u)
        v = getattr(v, 'magnitude', v)
        pressure = _as_magnitude(pressure, 'hPa')
        x = np.full_like(pressure, xloc, dtype=float)

        args = (x, pressure, u, v) if c is None else (x, pressure, u, v, c)
        b = self.ax.barbs(*args, transform=self.ax.get_yaxis_transform(which='tick2'),
                          clip_on=True, zorder=2, **kwargs)

        # Override the default clip box, which is the axes rectangle, so we can have
        # barbs that extend outside.
        ax_bbox = transforms.Bbox([[xloc - x_clip_radius, -y_clip_radius],
                                   [xloc + x_clip_radius, 1.0 + y_clip_radius]])
        b.set_clip_box(transforms.TransformedBbox(ax_bbox, self.ax.transAxes))
        return b

    def plot_relative_humidity_lines(self, relative_humidity=None, label_index=3, **kwargs):
        r"""Plot moist static energy the profile would have at fixed relative humidities.

        These lines play the role of a skew-T's mixing-ratio lines, but they belong to the
        plotted sounding: each is :math:`s + L_v \, \mathrm{RH} \, q_s`.

        Parameters
        ----------
        relative_humidity : array-like, optional
            Relative humidities as fractions (0-1). Defaults to 0.1, 0.2, ... 0.9.
        label_index : int or None, optional
            Index of the sounding level where each line is labeled with its percentage.
            None turns labels off. Defaults to 3.
        kwargs
            Other keyword arguments to pass to :class:`matplotlib.collections.LineCollection`

        Returns
        -------
        matplotlib.collections.LineCollection
            instance created

        """
        prof = self._require_profile()
        if self.relative_humidity_lines:
            self.relative_humidity_lines.remove()

        if relative_humidity is None:
            relative_humidity = np.arange(1, 10) / 10
        relative_humidity = _as_magnitude(relative_humidity, 'dimensionless')

        p = prof['pressure'].m_as('hPa')
        lines = [moist_static_energy(prof['height'], prof['temperature'],
                                     rh * prof['saturation_specific_humidity']).m_as('kJ/kg')
                 for rh in relative_humidity]

        kwargs.setdefault('colors', 'grey')
        kwargs.setdefault('linewidths', 0.7)
        kwargs.setdefault('zorder', Line2D.zorder - 0.001)
        self.relative_humidity_lines = self.ax.add_collection(
            LineCollection([np.column_stack((h, p)) for h in lines], **kwargs))

        if label_index is not None:
            for rh, h in zip(relative_humidity, lines, strict=True):
                self.ax.text(h[label_index] - 1, p[label_index], f'{100 * rh:.0f}',
                             fontsize=8, color='dimgrey', ha='right', clip_on=True)
        return self.relative_humidity_lines

    def plot_parcel(self, parcel_mse=None, below_lcl_alpha=0.35, **kwargs):
        r"""Plot the path of the undilute lifted parcel, up to its top.

        The path is the vertical line of constant :math:`h`. It is drawn faintly below the
        LCL, where the :math:`h` versus :math:`h_s` comparison does not test buoyancy.
        It steps right at the 0 degC level, where the parcel's condensate freezes (see
        ``max_condensate`` in :meth:`plot_profile`). Above the LCL the path ends where the
        parcel stops being buoyant, as in
        :meth:`plot_entraining_parcels`. See :meth:`plot_parcel_source` to mark the layer
        the parcel comes from.

        Parameters
        ----------
        parcel_mse : `pint.Quantity`, optional
            Moist static energy of the parcel. Defaults to the mixed-layer parcel computed
            by :meth:`plot_profile`.
        below_lcl_alpha : float, optional
            Strength of the path's color below the LCL, relative to above it; the color is
            blended toward white rather than made transparent. Defaults to 0.35.
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.plot`

        Returns
        -------
        list[matplotlib.lines.Line2D]
            lines plotted

        """
        prof = self._require_profile()
        if parcel_mse is None:
            parcel_mse = prof['parcel_mse']
        p = prof['pressure'].m_as('hPa')
        lcl_p = prof['lcl_pressure'].m_as('hPa')
        jump = prof['freezing_jump'].m_as('kJ/kg')
        parcel = (parcel_mse - prof['parcel_mse'] + prof['parcel_path']).m_as('kJ/kg')

        buoyant = parcel > prof['buoyancy_threshold'].m_as('kJ/kg')
        top, _ = _parcel_top(buoyant, max(prof['lcl_index'], 1), p, MIN_INHIBITION_DEPTH)
        path = _freezing_step(parcel[:top + 2], p[:top + 2], prof['freezing_index'],
                              _as_magnitude(prof['freezing_pressure'] or 0, 'hPa'), jump)
        below, above = _split_path(*path, lcl_p)

        kwargs.setdefault('color', PARCEL_GREEN)
        kwargs.setdefault('linewidth', 1.5)
        lines = []
        if below is not None:
            lines += self.ax.plot(*below.T, **{**kwargs, 'color': _faded(kwargs['color'],
                                                                         below_lcl_alpha)})
        if above is not None:
            lines += self.ax.plot(*above.T, **kwargs)
        return lines

    def plot_parcel_source(self, **kwargs):
        r"""Mark the mixed layer that the lifted parcel is averaged from.

        Draws a pale box from the lowest level up through ``mixed_layer_depth``, centered on
        the undilute parcel's :math:`h` (the layer's mass-weighted mean) and wide enough to
        hold every value of the environment's :math:`h` in the layer.

        Parameters
        ----------
        kwargs
            Other keyword arguments to pass to :meth:`matplotlib.axes.Axes.fill`

        Returns
        -------
        matplotlib.patches.Polygon
            The box

        """
        prof = self._require_profile()
        p = prof['pressure'].m_as('hPa')
        mse = prof['mse'].m_as('kJ/kg')
        bottom = p[0]
        top = bottom - prof['mixed_layer_depth'].m_as('hPa')
        layer_mse = np.append(mse[p >= top], np.interp(top, p[::-1], mse[::-1]))
        center = prof['parcel_mse'].m_as('kJ/kg')
        half_width = np.abs(layer_mse - center).max()
        left, right = center - half_width, center + half_width
        kwargs.setdefault('facecolor', (*PARCEL_GREEN[:3], 0.2))
        kwargs.setdefault('edgecolor', PARCEL_GREEN)
        kwargs.setdefault('linewidth', 0.8)
        kwargs.setdefault('zorder', Line2D.zorder - 0.5)  # Over shading, under lines
        return self.ax.fill([left, right, right, left], [bottom, bottom, top, top],
                            **kwargs)[0]

    def shade_cape(self, parcel_mse=None, **kwargs):
        r"""Shade where the undilute parcel is buoyant above its LCL.

        That is where its :math:`h` exceeds the buoyancy threshold, :math:`h_{s,v}` (or
        :math:`h_s` if the profile was plotted with ``virtual=False``). The shaded area is
        roughly proportional to CAPE.

        Parameters
        ----------
        parcel_mse : `pint.Quantity`, optional
            Moist static energy of the parcel. Defaults to the mixed-layer parcel computed
            by :meth:`plot_profile`.
        kwargs
            Other keyword arguments to pass to :meth:`matplotlib.axes.Axes.fill_betweenx`

        Returns
        -------
        :class:`matplotlib.collections.PolyCollection`

        """
        prof = self._require_profile()
        if parcel_mse is None:
            parcel_mse = prof['parcel_mse']
        p = prof['pressure'].m_as('hPa')
        threshold = prof['buoyancy_threshold'].m_as('kJ/kg')
        parcel = (parcel_mse - prof['parcel_mse'] + prof['parcel_path']).m_as('kJ/kg')
        kwargs.setdefault('color', 'green')
        kwargs.setdefault('alpha', 0.3)
        kwargs.setdefault('linewidth', 0)
        return self.ax.fill_betweenx(p, parcel, threshold,
                                     where=(parcel > threshold)
                                     & (p <= prof['lcl_pressure'].m_as('hPa')),
                                     interpolate=True, **kwargs)

    def shade_cin(self, **kwargs):
        r"""Shade the lifted parcel's negative buoyancy below its level of free convection.

        Below the LCL this is where the parcel's :math:`s_v` is less than the environment's;
        from the LCL to the LFC, where its :math:`h` is less than :math:`h_{s,v}`. (Without
        the virtual correction, :math:`s` and :math:`h_s` are used.)

        Parameters
        ----------
        kwargs
            Other keyword arguments to pass to :meth:`matplotlib.axes.Axes.fill_betweenx`

        Returns
        -------
        list[matplotlib.collections.PolyCollection]
            The shading below the LCL and, if there is an LFC, from the LCL to the LFC

        """
        prof = self._require_profile()
        p = prof['pressure'].m_as('hPa')
        k = prof['lcl_index']
        lcl_p = prof['lcl_pressure'].m_as('hPa')
        kwargs.setdefault('color', 'purple')
        kwargs.setdefault('alpha', 0.3)
        kwargs.setdefault('linewidth', 0)

        def through_lcl(values, stop=None):
            """Values at the levels below the LCL (or from it to ``stop``), and at the LCL."""
            at_lcl = np.interp(lcl_p, p[::-1], values[::-1])
            if stop is None:
                return np.append(values[:k], at_lcl)
            return np.insert(values[k:stop + 1], 0, at_lcl)

        parcel = through_lcl(prof['parcel_subcloud'].m_as('kJ/kg'))
        env = through_lcl(prof['subcloud_reference'].m_as('kJ/kg'))
        layer = np.append(p[:k], lcl_p)
        shading = [self.ax.fill_betweenx(layer, parcel, env, where=parcel < env,
                                         interpolate=True, **kwargs)]

        if prof['lfc_index'] is not None:
            stop = prof['lfc_index']
            threshold = through_lcl(prof['buoyancy_threshold'].m_as('kJ/kg'), stop)
            parcel = through_lcl(prof['parcel_path'].m_as('kJ/kg'), stop)
            layer = np.insert(p[k:stop + 1], 0, lcl_p)
            shading.append(self.ax.fill_betweenx(layer, parcel, threshold,
                                                 where=parcel < threshold,
                                                 interpolate=True, **kwargs))
        return shading

    def plot_lcl(self, **kwargs):
        r"""Draw a thin horizontal line across the diagram at the lifted parcel's LCL.

        Parameters
        ----------
        kwargs
            Other keyword arguments to pass to :meth:`matplotlib.axes.Axes.axhline`

        Returns
        -------
        tuple[matplotlib.lines.Line2D, matplotlib.text.Text]
            The line and its label

        """
        prof = self._require_profile()
        lcl_p = prof['lcl_pressure'].m_as('hPa')
        kwargs.setdefault('color', 'darkorange')
        kwargs.setdefault('linewidth', 0.8)
        line = self.ax.axhline(lcl_p, **kwargs)
        label = self.ax.text(0.005, lcl_p, 'LCL', transform=self.ax.get_yaxis_transform(),
                             va='bottom', fontsize=8, color=kwargs['color'])
        return line, label

    def mark_level(self, level, width=None, **kwargs):
        r"""Mark a pressure level (such as the LCL or LFC) with a short bar on :math:`h_s`.

        Parameters
        ----------
        level : `pint.Quantity`
            Pressure of the level
        width : `pint.Quantity`, optional
            Width of the bar. Defaults to 4 kJ/kg.
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.plot`

        Returns
        -------
        list[matplotlib.lines.Line2D]
            lines plotted

        """
        prof = self._require_profile()
        if width is None:
            width = units.Quantity(4, 'kJ/kg')
        p = prof['pressure'].m_as('hPa')
        lev = level.m_as('hPa')
        h = np.interp(lev, p[::-1], prof['smse'].m_as('kJ/kg')[::-1])
        half = width.m_as('kJ/kg') / 2
        kwargs.setdefault('linewidth', 3)
        return self.ax.plot([h - half, h + half], [lev, lev], **kwargs)

    def plot_displacement_whiskers(self, levels=None, displacement=None, all_curves=False,
                                   **kwargs):
        r"""Show how :math:`h_s` would shift if the air were displaced adiabatically.

        An adiabatic displacement of ``displacement`` up and down leaves :math:`s` and
        :math:`h` unchanged, but moves :math:`h_s` along a tilted whisker. That tilt is the
        one nonlinear effect the diagram needs to show: how gravity waves or larger-scale
        vertical motion move :math:`h_s` relative to the conserved curves. The whiskers are
        labeled for the legend. See also :meth:`plot_adiabat_ruling`.

        Parameters
        ----------
        levels : `pint.Quantity`, optional
            Target pressures; the nearest sounding level to each is used. Defaults to
            every 100 hPa from 900 to 200 hPa.
        displacement : `pint.Quantity`, optional
            Pressure displacement each way. Defaults to 10 hPa.
        all_curves : bool, optional
            Also draw the (vertical) whiskers on :math:`s` and :math:`h`. Defaults to False.
        kwargs
            Other keyword arguments to pass to :class:`matplotlib.collections.LineCollection`

        Returns
        -------
        matplotlib.collections.LineCollection
            instance created

        """
        prof = self._require_profile()
        if levels is None:
            levels = units.Quantity(np.arange(900, 100, -100), 'hPa')
        if displacement is None:
            displacement = units.Quantity(10, 'hPa')

        p = prof['pressure']
        segments, colors = [], []
        for level in levels[(levels <= p[0]) & (levels >= p[-1])]:
            i = np.argmin(np.abs(p - level))
            temperature = prof['temperature'][i].to('K')
            density = p[i] / (Rd * temperature)
            dz = -displacement / (density * g)
            dt = (-g / Cp_d * dz).to('K')
            dqs = (_saturation_specific_humidity(p[i] + displacement, temperature + dt)
                   - prof['saturation_specific_humidity'][i])
            dhs = (g * dz + Cp_d * dt + Lv * dqs).m_as('kJ/kg')

            p_pair = [(p[i] - displacement).m_as('hPa'), (p[i] + displacement).m_as('hPa')]
            smse = prof['smse'][i].m_as('kJ/kg')
            segments.append(np.column_stack(([smse - dhs, smse + dhs], p_pair)))
            colors.append('r')
            if all_curves:
                for name, color in (('dse', 'k'), ('mse', 'b')):
                    value = prof[name][i].m_as('kJ/kg')
                    segments.append(np.column_stack(([value, value], p_pair)))
                    colors.append(color)

        kwargs.setdefault('colors', colors)
        kwargs.setdefault('linewidths', 3)
        kwargs.setdefault('label', f'$\\pm${displacement.m_as("hPa"):g} hPa adiabatic'
                          if segments else '_nolegend_')
        return self.ax.add_collection(LineCollection(segments, **kwargs))

    def plot_adiabat_ruling(self, dse=None, **kwargs):
        r"""Rule the diagram with saturation moist static energy along dry adiabats.

        Air displaced adiabatically keeps its :math:`s`, so its temperature at each pressure
        is :math:`T = (s - g z)/c_p`, using the sounding's heights, and its saturation moist
        static energy follows :math:`h_s = s + L_v q_s(T, p)`. Each line is that path for
        one value of :math:`s`. The line through any point of the environment's
        :math:`h_s` curve shows how that air's :math:`h_s` changes when displaced, just as
        the whiskers of :meth:`plot_displacement_whiskers` do. This is an alternative to
        those whiskers, playing the role of a skew-T's adiabats.

        Parameters
        ----------
        dse : `pint.Quantity`, optional
            Dry static energies of the lines. Defaults to every 5 kJ/kg across the
            current energy axis.
        kwargs
            Other keyword arguments to pass to :class:`matplotlib.collections.LineCollection`

        Returns
        -------
        matplotlib.collections.LineCollection
            instance created

        """
        prof = self._require_profile()
        if self.adiabat_ruling:
            self.adiabat_ruling.remove()
        if dse is None:
            left, right = self.ax.get_xlim()
            dse = units.Quantity(np.arange(5 * np.ceil(left / 5), right, 5), 'kJ/kg')

        pressure, height = prof['pressure'], prof['height']
        p = pressure.m_as('hPa')
        lines = []
        for s0 in np.atleast_1d(dse.m_as('J/kg')):
            temperature = ((units.Quantity(s0, 'J/kg') - g * height) / Cp_d).to('K')
            valid = temperature.m > 150  # Too cold to matter, and beyond the fits
            smse = (units.Quantity(s0, 'J/kg') + Lv * _saturation_specific_humidity(
                pressure[valid], temperature[valid])).m_as('kJ/kg')
            lines.append(np.column_stack((smse, p[valid])))

        kwargs.setdefault('colors', 'tab:red')
        kwargs.setdefault('alpha', 0.25)
        kwargs.setdefault('linewidths', 0.6)
        kwargs.setdefault('zorder', Line2D.zorder - 0.6)
        self.adiabat_ruling = self.ax.add_collection(LineCollection(lines, **kwargs))
        return self.adiabat_ruling

    def plot_entraining_parcels(self, entrainment_rates=None, parcel_h_std=None,
                                ensemble_size=7, below_lcl_alpha=0.35, **kwargs):
        r"""Plot an ensemble of entraining parcels, each drawn up to its detrainment level.

        The parcels start from the mixed-layer parcel :math:`h_0` computed by
        :meth:`plot_profile`, offset by :math:`\delta`. The offsets are not a random
        sample: they are ``ensemble_size`` evenly spaced quantiles of a normal
        distribution with standard deviation ``parcel_h_std``, so the ensemble is
        symmetric and the same every time. Without entrainment only the mean parcel is
        drawn, as the single vertical line, but every member counts in the detrainment
        histogram. Each parcel rises undiluted through the
        mixed layer, then entrains environmental air at a fixed rate :math:`\epsilon` per
        unit height:

        .. math:: \frac{dh_p}{dz} = -\epsilon \left( h_p - h \right)

        Above the LCL of the undilute parcel, a parcel detrains at the first level above
        which it is no longer buoyant (:math:`h_p \le h_{s,v}`, or :math:`h_s` without the
        virtual correction). Paths are shaded from dark green (least entrainment) to light
        green (most), and drawn paler below that LCL, where this test does not apply. All
        parcels gain the undilute parcel's freezing jump at the 0 degC level.
        Parcels that are never buoyant end just above the LCL; they are counted in the
        ``never_buoyant_count`` attribute, and the pressure where their paths end is the
        ``never_buoyant_top`` attribute.

        Parameters
        ----------
        entrainment_rates : `pint.Quantity`, optional
            Entrainment rates (inverse length). Defaults to 0, 0.25, 0.5, 1, and 2 /km:
            undilute, then doubling.
        parcel_h_std : `pint.Quantity`, optional
            Standard deviation of the parcels' starting moist static energy. Defaults to
            2000 J/kg.
        ensemble_size : int, optional
            Number of starting values. Each is combined with every entrainment rate.
            An odd number includes the undisturbed parcel. Defaults to 7.
        below_lcl_alpha : float, optional
            Strength of the paths' color below the LCL, relative to above it; the color is
            blended toward white rather than made transparent, so that overlapping paths
            stay pale. Defaults to 0.35.
        kwargs
            Other keyword arguments to pass to :class:`matplotlib.collections.LineCollection`.
            Passing ``colors`` overrides the shading by entrainment rate.

        Returns
        -------
        `pint.Quantity`
            Detrainment pressures of the parcels that became buoyant. These are also
            stored as the ``detrainment_pressures`` attribute.

        See Also
        --------
        plot_detrainment_histogram

        """
        prof = self._require_profile()
        if entrainment_rates is None:
            entrainment_rates = units.Quantity([0, 0.25, 0.5, 1, 2], '1/km')
        if parcel_h_std is None:
            parcel_h_std = units.Quantity(2000, 'J/kg')

        p = prof['pressure'].m_as('hPa')
        mse = prof['mse'].m_as('J/kg')
        threshold = prof['buoyancy_threshold'].m_as('J/kg')
        lcl_p = prof['lcl_pressure'].m_as('hPa')
        dz = np.diff(prof['height'].m_as('m'))
        # Layer-mean environment that each parcel relaxes toward between levels
        mse_layer = 0.5 * (mse[1:] + mse[:-1])
        rates = entrainment_rates.m_as('1/m')
        start = prof['mixed_layer_top']
        freezing = prof['freezing_index']
        jump = prof['freezing_jump'].m_as('J/kg')
        freezing_p = _as_magnitude(prof['freezing_pressure'] or 0, 'hPa')
        offsets = _gaussian_representatives(parcel_h_std.m_as('J/kg'), ensemble_size)

        rate_colors = _rate_colors(rates)

        segments, below_segments, detrain = [], [], []
        colors, below_colors = [], []
        self.never_buoyant_count = 0
        never_tops = []
        for rate, color in zip(rates, rate_colors, strict=True):
            # (offset, draw it, count it). Undilute parcels differ only by a constant, so
            # draw just their mean, but count every member in the histogram.
            members = [(offset, True, True) for offset in offsets]
            if rate == 0:
                members = [(0., True, False)] + [(offset, False, True)
                                                 for offset in offsets]
            for offset, draw, count in members:
                # Exact solution across each layer, so coarse soundings cannot overshoot
                retain = np.exp(-rate * dz)
                parcel = np.empty_like(mse)
                parcel[:start + 1] = prof['parcel_mse'].m_as('J/kg') + offset
                if freezing is not None and freezing <= start:
                    parcel[freezing:start + 1] += jump
                for k in range(start + 1, len(mse)):
                    parcel[k] = (mse_layer[k - 1]
                                 + (parcel[k - 1] - mse_layer[k - 1]) * retain[k - 1]
                                 + (jump if k == freezing else 0))

                top, detrains = _parcel_top(parcel > threshold,
                                            max(start, prof['lcl_index'], 1),
                                            p, MIN_INHIBITION_DEPTH)
                if count and detrains:
                    detrain.append(p[top])
                elif count:
                    self.never_buoyant_count += 1
                    never_tops.append(p[min(top + 1, len(p) - 1)])  # Where its path ends
                if not draw:
                    continue
                path = _freezing_step(parcel[:top + 2] / 1000, p[:top + 2], freezing,
                                      freezing_p, jump / 1000)
                below, above = _split_path(*path, lcl_p)
                if below is not None:
                    below_segments.append(below)
                    below_colors.append(_faded(color, below_lcl_alpha))
                if above is not None:
                    segments.append(above)
                    colors.append(color)

        kwargs.setdefault('linewidths', 0.8)
        if 'colors' in kwargs:
            below_colors = _faded(kwargs['colors'], below_lcl_alpha)
            colors = kwargs.pop('colors')
        self.ax.add_collection(LineCollection(below_segments, colors=below_colors,
                                              **kwargs))
        self.ax.add_collection(LineCollection(segments, colors=colors, **kwargs))
        self.detrainment_pressures = units.Quantity(np.array(detrain), 'hPa')
        self.never_buoyant_top = (units.Quantity(np.mean(never_tops), 'hPa') if never_tops
                                  else None)
        return self.detrainment_pressures

    def plot_detrainment_histogram(self, detrainment_pressures=None, bins=None, rect=None,
                                   never_buoyant=None, never_buoyant_pressure=None,
                                   **kwargs):
        r"""Add a side panel showing the distribution of parcel detrainment levels.

        Percentages are of all parcels. Parcels that were never buoyant appear as a thin
        dark spike at the top of their short paths, just above the LCL.

        Parameters
        ----------
        detrainment_pressures : `pint.Quantity`, optional
            Defaults to those found by the last call to :meth:`plot_entraining_parcels`.
        never_buoyant : int, optional
            Number of parcels that were never buoyant. Defaults to the count from the last
            call to :meth:`plot_entraining_parcels` when ``detrainment_pressures`` is not
            given, and to 0 otherwise.
        never_buoyant_pressure : `pint.Quantity`, optional
            Where to draw the never-buoyant spike. Defaults to where those parcels' paths
            ended in the last call to :meth:`plot_entraining_parcels`, or else the LCL.
        bins : array-like, optional
            Pressure bin edges in hPa. Defaults to 21 edges spanning the plotted
            sounding. Parcels outside the bins are counted in the end bins.
        rect : tuple[float, float, float, float], optional
            Position (left, bottom, width, height) of the panel, in the main axes'
            normalized coordinates. Defaults to a strip just right of the main axes, beyond
            room for wind barbs: (1.06, 0, 0.15, 1).
        kwargs
            Other keyword arguments to pass to :meth:`matplotlib.axes.Axes.barh`

        Returns
        -------
        `matplotlib.axes.Axes`
            The histogram panel

        """
        if detrainment_pressures is None:
            if self.detrainment_pressures is None:
                raise ValueError('Call plot_entraining_parcels() first, or pass '
                                 'detrainment_pressures.')
            detrainment_pressures = self.detrainment_pressures
            if never_buoyant is None:
                never_buoyant = self.never_buoyant_count
        never_buoyant = never_buoyant or 0
        if bins is None:
            p = (self.profile['pressure'].m_as('hPa') if self.profile is not None
                 else np.array([1000., 150.]))
            bins = np.linspace(p[0], p[-1], 21)
        bins = np.sort(_as_magnitude(bins, 'hPa'))
        if rect is None:
            rect = (1.06, 0, 0.15, 1)

        detrained = np.clip(_as_magnitude(detrainment_pressures, 'hPa'), bins[0], bins[-1])
        counts, _ = np.histogram(detrained, bins=bins)
        total = max(detrained.size + never_buoyant, 1)
        percent = 100 * counts / total

        hist_ax = self.ax.inset_axes(rect, sharey=self.ax)
        kwargs.setdefault('color', 'lightgrey')
        kwargs.setdefault('edgecolor', 'k')
        hist_ax.barh(0.5 * (bins[1:] + bins[:-1]), percent, height=np.diff(bins), **kwargs)
        hist_ax.set_xscale('function', functions=(lambda x: np.sqrt(np.clip(x, 0, None)),
                                                  np.square))
        if never_buoyant_pressure is None:
            never_buoyant_pressure = self.never_buoyant_top
            if never_buoyant_pressure is None and self.profile is not None:
                never_buoyant_pressure = self.profile['lcl_pressure']
        if never_buoyant and never_buoyant_pressure is not None:
            spike_p = never_buoyant_pressure.m_as('hPa')
            hist_ax.barh(spike_p, 100 * never_buoyant / total, height=4, color='dimgrey',
                         linewidth=0)
            hist_ax.text(100 * never_buoyant / total, spike_p, ' never\n buoyant',
                         va='center', fontsize=7, color='dimgrey')
        hist_ax.set_xlim(0, 100)
        hist_ax.set_xticks([0, 10, 40, 100])
        hist_ax.set_xlabel('Detrainment (%)')
        hist_ax.tick_params(labelleft=False)
        hist_ax.grid(True, alpha=0.3)
        return hist_ax

    def add_rce_reference(self, position=None, cooling_rate=None, cooling_layer=None,
                          surface_flux=None, flux_layer_depth=None, duration=None):
        r"""Draw radiative-convective equilibrium reference boxes, to scale.

        Area on this diagram is energy per unit area, :math:`\Delta h \Delta p / g`. Two
        boxes share a vertical baseline at ``position``: one, extending left, holds a day
        of radiative cooling of ``cooling_layer``; the other, extending right, holds a
        day of surface enthalpy flux spread through the lowest ``flux_layer_depth``. In
        radiative-convective equilibrium the two areas are equal.

        Parameters
        ----------
        position : `pint.Quantity`, optional
            Energy coordinate of the shared baseline. Defaults to just inside the left edge
            of the current energy axis, so call this after setting the x limits.
        cooling_rate : `pint.Quantity`, optional
            Radiative cooling rate (positive for cooling). Defaults to 1.3 K/day.
        cooling_layer : `pint.Quantity`, optional
            Bottom and top pressures of the cooled layer. Defaults to 1000 to 200 hPa.
        surface_flux : `pint.Quantity`, optional
            Surface sensible plus latent heat flux. Defaults to 116 W/m^2.
        flux_layer_depth : `pint.Quantity`, optional
            Depth of the layer that receives the surface flux. Defaults to 90 hPa.
        duration : `pint.Quantity`, optional
            Time over which both are accumulated. Defaults to 1 day.

        Returns
        -------
        tuple[matplotlib.patches.Polygon, matplotlib.patches.Polygon]
            The cooling box and the flux box

        """
        defaults = {'cooling_rate': (1.3, 'K/day'), 'cooling_layer': ([1000, 200], 'hPa'),
                    'surface_flux': (116, 'W/m^2'), 'flux_layer_depth': (90, 'hPa'),
                    'duration': (1, 'day')}
        given = {'cooling_rate': cooling_rate, 'cooling_layer': cooling_layer,
                 'surface_flux': surface_flux, 'flux_layer_depth': flux_layer_depth,
                 'duration': duration}
        (cooling_rate, cooling_layer, surface_flux, flux_layer_depth,
         duration) = (units.Quantity(*defaults[k]) if v is None else v
                      for k, v in given.items())

        bottom, top = sorted(cooling_layer.m_as('hPa'), reverse=True)
        cooling_width = (Cp_d * cooling_rate * duration).m_as('kJ/kg')
        flux_width = (surface_flux * duration * g / flux_layer_depth).m_as('kJ/kg')
        flux_top = bottom - flux_layer_depth.m_as('hPa')

        if position is None:
            left, right = self.ax.get_xlim()
            x0 = left + 0.03 * (right - left) + cooling_width
        else:
            x0 = position.m_as('kJ/kg')

        self.ax.axvline(x0, linewidth=0.5, color='grey')
        cooling = self.ax.fill([x0, x0 - cooling_width, x0 - cooling_width, x0],
                               [bottom, bottom, top, top], color='c', alpha=0.9)[0]
        flux = self.ax.fill([x0, x0 + flux_width, x0 + flux_width, x0],
                            [bottom, bottom, flux_top, flux_top], color='orange',
                            alpha=0.5)[0]
        self.ax.annotate(f'cooling\n{cooling_rate.m_as("K/day"):g} K/day',
                         xy=(x0 - cooling_width, top), xytext=(0, 5),
                         textcoords='offset points', color='c', fontsize=8)
        self.ax.annotate(f'surface flux\n{surface_flux.m_as("W/m^2"):g} W m$^{{-2}}$',
                         xy=(x0, flux_top), xytext=(0, 5), textcoords='offset points',
                         color='darkorange', fontsize=8)
        return cooling, flux
