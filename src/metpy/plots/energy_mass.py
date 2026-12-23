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

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.transforms as transforms
import numpy as np
from scipy.stats import norm

from ..calc import (dry_static_energy, mixed_layer, mixing_ratio_from_specific_humidity,
                    moist_static_energy, saturation_mixing_ratio,
                    specific_humidity_from_mixing_ratio, virtual_temperature)
from ..calc.tools import _delete_masked_points
from ..constants import Cp_d, g, Lv, Rd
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


@exporter.export
class EnergyMassDiagram:
    r"""Make energy-mass diagrams of soundings.

    The x-axis is specific static energy (kJ/kg) and the y-axis is pressure (hPa), linear
    and increasing downward, so that equal vertical distances hold equal masses of air.
    On these axes:

    * a parcel lifted without mixing conserves moist static energy :math:`h`, so its path
      is a vertical line;
    * the parcel is buoyant (approximately) where that line lies to the right of the
      environmental saturation moist static energy :math:`h_s`;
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
        self.detrainment_pressures = None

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

    def plot_profile(self, pressure, temperature, specific_humidity, height=None, *,
                     surface_height=None, mixed_layer_depth=None, shade_moisture=True,
                     fit_xlim=True, linewidth=2, **kwargs):
        r"""Compute and plot the dry, moist, and saturation moist static energy profiles.

        The profile is kept (as the ``profile`` attribute) so that later layers can use it.
        It includes the lifted parcel's moist static energy: the mass-weighted mean of
        :math:`h` over the lowest ``mixed_layer_depth``.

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
        shade_moisture : bool, optional
            Shade the latent energy :math:`L_v q` between :math:`s` and :math:`h`.
            Defaults to True.
        fit_xlim : bool, optional
            Fit the energy axis to the profiles plotted so far, with
            :meth:`fit_energy_limits`. Defaults to True.
        linewidth : float, optional
            Width of the three profile lines. Defaults to 2.
        kwargs
            Other keyword arguments to pass to :func:`~matplotlib.pyplot.plot`

        Returns
        -------
        dict
            The plotted artists, keyed ``'dse'``, ``'mse'``, ``'smse'``, and (if shaded)
            ``'moisture'``

        """
        if height is None:
            if surface_height is None:
                surface_height = units.Quantity(0., 'm')
            height = _hydrostatic_height(pressure, temperature, specific_humidity,
                                         surface_height)
        if mixed_layer_depth is None:
            mixed_layer_depth = units.Quantity(50, 'hPa')

        sat_q = _saturation_specific_humidity(pressure, temperature)
        mse = moist_static_energy(height, temperature, specific_humidity)
        self.profile = {
            'pressure': pressure,
            'temperature': temperature,
            'specific_humidity': specific_humidity,
            'saturation_specific_humidity': sat_q,
            'height': height,
            'dse': dry_static_energy(height, temperature),
            'mse': mse,
            'smse': moist_static_energy(height, temperature, sat_q),
            'parcel_mse': mixed_layer(pressure, mse, depth=mixed_layer_depth)[0],
            # Index of the first level at or above the top of the mixed layer
            'mixed_layer_top': int(np.argmax(pressure <= pressure[0] - mixed_layer_depth)),
        }
        self._profiles.append(self.profile)

        prof = self.profile
        kwargs.setdefault('linewidth', linewidth)
        artists = {
            'dse': self.plot(pressure, prof['dse'], color='k', label='$s$', **kwargs)[0],
            'mse': self.plot(pressure, prof['mse'], color='b', label='$h$', **kwargs)[0],
            'smse': self.plot(pressure, prof['smse'], color='r', label='$h_s$',
                              **kwargs)[0],
        }
        if shade_moisture:
            artists['moisture'] = self.ax.fill_betweenx(
                pressure.m_as('hPa'), prof['dse'].m_as('kJ/kg'), prof['mse'].m_as('kJ/kg'),
                color='deepskyblue', alpha=0.5, linewidth=0)
        if fit_xlim:
            self.fit_energy_limits()
        return artists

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
                             prof['parcel_mse'].m_as('kJ/kg')))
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

    def plot_parcel(self, parcel_mse=None, **kwargs):
        r"""Plot the path of an undilute parcel, a vertical line of constant :math:`h`.

        Parameters
        ----------
        parcel_mse : `pint.Quantity`, optional
            Moist static energy of the parcel. Defaults to the mixed-layer parcel computed
            by :meth:`plot_profile`.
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
        kwargs.setdefault('color', 'g')
        kwargs.setdefault('linewidth', 1.5)
        p = prof['pressure']
        return self.plot(units.Quantity([p[0].m_as('hPa'), p[-1].m_as('hPa')], 'hPa'),
                         units.Quantity([parcel_mse.m_as('kJ/kg')] * 2, 'kJ/kg'), **kwargs)

    def shade_cape(self, parcel_mse=None, **kwargs):
        r"""Shade where an undilute parcel's :math:`h` exceeds the environment's :math:`h_s`.

        This is the energy-mass view of positive buoyancy: the shaded area is roughly
        proportional to CAPE.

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
        smse = prof['smse'].m_as('kJ/kg')
        parcel = np.full_like(smse, parcel_mse.m_as('kJ/kg'))
        kwargs.setdefault('color', 'green')
        kwargs.setdefault('alpha', 0.3)
        kwargs.setdefault('linewidth', 0)
        return self.ax.fill_betweenx(prof['pressure'].m_as('hPa'), parcel, smse,
                                     where=parcel > smse, interpolate=True, **kwargs)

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

    def plot_displacement_whiskers(self, levels=None, displacement=None, **kwargs):
        r"""Show how each profile would shift if displaced adiabatically up and down.

        At each level, an adiabatic displacement of ``displacement`` leaves :math:`s` and
        :math:`h` unchanged (vertical whiskers), while :math:`h_s` changes along a tilted
        whisker. This shows at a glance how gravity waves or larger-scale vertical motion
        move the curves relative to one another.

        Parameters
        ----------
        levels : `pint.Quantity`, optional
            Target pressures; the nearest sounding level to each is used. Defaults to
            every 100 hPa from 900 to 200 hPa.
        displacement : `pint.Quantity`, optional
            Pressure displacement each way. Defaults to 10 hPa.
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
        for level in levels:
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
            for name, color in (('dse', 'k'), ('mse', 'b')):
                value = prof[name][i].m_as('kJ/kg')
                segments.append(np.column_stack(([value, value], p_pair)))
                colors.append(color)

        kwargs.setdefault('colors', colors)
        kwargs.setdefault('linewidths', 3)
        return self.ax.add_collection(LineCollection(segments, **kwargs))

    def plot_entraining_parcels(self, entrainment_rates=None, surface_mse_spread=None,
                                ensemble_size=21, **kwargs):
        r"""Plot an ensemble of entraining parcels, each drawn up to its detrainment level.

        The parcels start from the mixed-layer parcel :math:`h_0` computed by
        :meth:`plot_profile`, offset by :math:`\delta`. The offsets are not a random
        sample: they are ``ensemble_size`` evenly spaced quantiles of a normal
        distribution with standard deviation ``surface_mse_spread``, so the ensemble is
        symmetric and the same every time. Each parcel rises undiluted through the mixed
        layer, then entrains environmental air at a fixed rate :math:`\epsilon` per unit
        height:

        .. math:: \frac{dh_p}{dz} = -\epsilon \left( h_p - h \right)

        A parcel detrains at the first level above which it is no longer buoyant
        (:math:`h_p \le h_s`).

        Parameters
        ----------
        entrainment_rates : `pint.Quantity`, optional
            Entrainment rates (inverse length). Defaults to 0 to 1.95 /km in steps of
            0.05 /km.
        surface_mse_spread : `pint.Quantity`, optional
            Standard deviation of the parcels' starting moist static energy. Defaults to
            2000 J/kg.
        ensemble_size : int, optional
            Number of starting values. Each is combined with every entrainment rate.
            An odd number includes the undisturbed parcel. Defaults to 21.
        kwargs
            Other keyword arguments to pass to :class:`matplotlib.collections.LineCollection`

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
            entrainment_rates = units.Quantity(np.arange(0, 2, 0.05), '1/km')
        if surface_mse_spread is None:
            surface_mse_spread = units.Quantity(2000, 'J/kg')

        p = prof['pressure'].m_as('hPa')
        mse = prof['mse'].m_as('J/kg')
        smse = prof['smse'].m_as('J/kg')
        dz = np.diff(prof['height'].m_as('m'))
        # Layer-mean environment that each parcel relaxes toward between levels
        mse_layer = 0.5 * (mse[1:] + mse[:-1])
        rates = entrainment_rates.m_as('1/m')
        start = prof['mixed_layer_top']
        offsets = _gaussian_representatives(surface_mse_spread.m_as('J/kg'), ensemble_size)

        segments, detrain = [], []
        for offset in offsets:
            for rate in rates:
                # Exact solution across each layer, so coarse soundings cannot overshoot
                retain = np.exp(-rate * dz)
                parcel = np.empty_like(mse)
                parcel[:start + 1] = prof['parcel_mse'].m_as('J/kg') + offset
                for k in range(start + 1, len(mse)):
                    parcel[k] = (mse_layer[k - 1]
                                 + (parcel[k - 1] - mse_layer[k - 1]) * retain[k - 1])

                buoyant = parcel > smse
                # Detrain at the first buoyant level above the mixed layer whose next level
                # up is not buoyant
                first = max(start, 1)
                tops = np.nonzero(buoyant[first:-1] & ~buoyant[first + 1:])[0] + first
                if tops.size:
                    top = tops[0]
                    detrain.append(p[top])
                elif buoyant[-1]:
                    top = len(p) - 2  # Buoyant to the top of the data
                    detrain.append(p[top])
                else:
                    top = start  # Never buoyant
                segments.append(np.column_stack((parcel[:top + 2] / 1000, p[:top + 2])))

        kwargs.setdefault('colors', 'g')
        kwargs.setdefault('linewidths', 0.6)
        self.ax.add_collection(LineCollection(segments, **kwargs))
        self.detrainment_pressures = units.Quantity(np.array(detrain), 'hPa')
        return self.detrainment_pressures

    def plot_detrainment_histogram(self, detrainment_pressures=None, bins=None, rect=None,
                                   **kwargs):
        r"""Add a side panel showing the distribution of parcel detrainment levels.

        Parameters
        ----------
        detrainment_pressures : `pint.Quantity`, optional
            Defaults to those found by the last call to :meth:`plot_entraining_parcels`.
        bins : array-like, optional
            Pressure bin edges in hPa. Defaults to 20 edges from 1000 to 150 hPa.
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
        if bins is None:
            bins = np.linspace(1000, 150, 20)
        bins = np.sort(_as_magnitude(bins, 'hPa'))
        if rect is None:
            rect = (1.06, 0, 0.15, 1)

        counts, _ = np.histogram(_as_magnitude(detrainment_pressures, 'hPa'), bins=bins)
        percent = 100 * counts / max(counts.sum(), 1)

        hist_ax = self.ax.inset_axes(rect, sharey=self.ax)
        kwargs.setdefault('color', 'lightgrey')
        kwargs.setdefault('edgecolor', 'k')
        hist_ax.barh(0.5 * (bins[1:] + bins[:-1]), percent, height=np.diff(bins), **kwargs)
        hist_ax.set_xscale('function', functions=(lambda x: np.sqrt(np.clip(x, 0, None)),
                                                  np.square))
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
