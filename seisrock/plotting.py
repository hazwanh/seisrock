# Plotting and Displaying Information of Seismic Data

import matplotlib.pyplot as plt
import numpy as np
####################################################################################

def display_header(stream):
    """
    Display min/max statistics for all non-zero trace headers,
    similar to Seismic Unix 'surange' command.

    Parameters
    ----------
    stream : obspy Stream object

    Return
    ------
    Header information of data

    Examples
    --------
    stream = read('data.su')
    display_header(stream)
    """
    from obspy import Stream
    import numpy as np

    n_traces = len(stream)

    # ── All SEGY/SU header fields ───────────────────────────────────────────────────
    header_fields = [
        'trace_sequence_number_within_line',
        'trace_sequence_number_within_segy_file',
        'original_field_record_number',
        'trace_number_within_the_original_field_record',
        'energy_source_point_number',
        'ensemble_number',
        'trace_number_within_the_ensemble',
        'trace_identification_code',
        'number_of_vertically_summed_traces_yielding_this_trace',
        'number_of_horizontally_stacked_traces_yielding_this_trace',
        'data_use',
        'distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group',
        'receiver_group_elevation',
        'surface_elevation_at_source',
        'source_depth_below_surface',
        'datum_elevation_at_receiver_group',
        'datum_elevation_at_source',
        'water_depth_at_source',
        'water_depth_at_group',
        'scalar_to_be_applied_to_all_elevations_and_depths',
        'scalar_to_be_applied_to_all_coordinates',
        'source_coordinate_x',
        'source_coordinate_y',
        'group_coordinate_x',
        'group_coordinate_y',
        'coordinate_units',
        'weathering_velocity',
        'subweathering_velocity',
        'uphole_time_at_source_in_ms',
        'uphole_time_at_group_in_ms',
        'source_static_correction_in_ms',
        'group_static_correction_in_ms',
        'total_static_applied_in_ms',
        'lag_time_A',
        'lag_time_B',
        'delay_recording_time',
        'mute_time_start_time_in_ms',
        'mute_time_end_time_in_ms',
        'number_of_samples_in_this_trace',
        'sample_interval_in_ms_for_this_trace',
        'gain_type_of_field_instruments',
        'instrument_gain_constant',
        'instrument_early_or_initial_gain',
        'correlated',
        'sweep_frequency_at_start',
        'sweep_frequency_at_end',
        'sweep_length_in_ms',
        'sweep_type',
        'sweep_trace_taper_length_at_start_in_ms',
        'sweep_trace_taper_length_at_end_in_ms',
        'taper_type',
        'alias_filter_frequency',
        'alias_filter_slope',
        'notch_filter_frequency',
        'notch_filter_slope',
        'low_cut_frequency',
        'high_cut_frequency',
        'low_cut_slope',
        'high_cut_slope',
        'year_data_recorded',
        'day_of_year',
        'hour_of_day',
        'minute_of_hour',
        'second_of_minute',
        'time_basis_code',
        'trace_weighting_factor',
        'geophone_group_number_of_roll_switch_position_one',
        'geophone_group_number_of_trace_number_one',
        'geophone_group_number_of_last_trace',
        'gap_size',
        'over_travel_associated_with_taper',
        'x_coordinate_of_ensemble_position_of_this_trace',
        'y_coordinate_of_ensemble_position_of_this_trace',
        'for_3d_poststack_data_this_field_is_for_in_line_number',
        'for_3d_poststack_data_this_field_is_for_cross_line_number',
        'shotpoint_number',
        'scalar_to_be_applied_to_the_shotpoint_number',
        'trace_value_measurement_unit',
        'transduction_constant_mantissa',
        'transduction_constant_exponent',
        'transduction_units',
        'device_trace_identifier',
        'scalar_to_be_applied_to_times',
        'source_measurement_mantissa',
        'source_measurement_exponent',
        'source_measurement_unit',
    ]

    # Short aliases matching SEGY/SU convention
    short_names = {
        'trace_sequence_number_within_line'                                          : 'tracl',
        'trace_sequence_number_within_segy_file'                                     : 'tracr',
        'original_field_record_number'                                               : 'fldr',
        'trace_number_within_the_original_field_record'                              : 'tracf',
        'energy_source_point_number'                                                 : 'ep',
        'ensemble_number'                                                            : 'cdp',
        'trace_number_within_the_ensemble'                                           : 'cdpt',
        'trace_identification_code'                                                  : 'trid',
        'number_of_vertically_summed_traces_yielding_this_trace'                     : 'nvs',
        'number_of_horizontally_stacked_traces_yielding_this_trace'                  : 'nhs',
        'data_use'                                                                   : 'duse',
        'distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group': 'offset',
        'receiver_group_elevation'                                                   : 'gelev',
        'surface_elevation_at_source'                                                : 'selev',
        'source_depth_below_surface'                                                 : 'sdepth',
        'datum_elevation_at_receiver_group'                                          : 'gdel',
        'datum_elevation_at_source'                                                  : 'sdel',
        'water_depth_at_source'                                                      : 'swdep',
        'water_depth_at_group'                                                       : 'gwdep',
        'scalar_to_be_applied_to_all_elevations_and_depths'                          : 'scalel',
        'scalar_to_be_applied_to_all_coordinates'                                    : 'scalco',
        'source_coordinate_x'                                                        : 'sx',
        'source_coordinate_y'                                                        : 'sy',
        'group_coordinate_x'                                                         : 'gx',
        'group_coordinate_y'                                                         : 'gy',
        'coordinate_units'                                                           : 'counit',
        'number_of_samples_in_this_trace'                                            : 'ns',
        'sample_interval_in_ms_for_this_trace'                                       : 'dt',
        'x_coordinate_of_ensemble_position_of_this_trace'                           : 'cdpx',
        'y_coordinate_of_ensemble_position_of_this_trace'                           : 'cdpy',
        'for_3d_poststack_data_this_field_is_for_in_line_number'                    : 'iline',
        'for_3d_poststack_data_this_field_is_for_cross_line_number'                 : 'xline',
        'shotpoint_number'                                                           : 'sp',
    }

    # ── Collect values and print ───────────────────────────────────────────────
    print(f"{'Header':<16} {'Min':>14} {'Max':>14}")
    print("-" * 50)

    for field in header_fields:
        try:
            if 'segy' in stream[0].stats:
                values = np.array([
                    getattr(tr.stats.segy.trace_header, field)
                    for tr in stream])
            elif 'su' in stream[0].stats:
                values = np.array([
                    getattr(tr.stats.su.trace_header, field)
                    for tr in stream])
            else:
                raise KeyError("Stream format not recognized as SEGY or SU.")

            # Skip if all zeros (same as surange behaviour)
            if np.all(values == 0):
                continue

            data_key = short_names.get(field, '')
            vmin   = values.min()
            vmax   = values.max()

            print(f"{data_key:<16} {vmin:>14} {vmax:>14}")

        except AttributeError:
            continue

    print("-" * 50)
    print(f"Number of traces : {n_traces}")
    print(f"Number of samples: {len(stream[0].data)}")
    print(f"Sample interval  : {stream[0].stats.delta * 1000:.4f} ms")

def get_header(stream, *keys):
    """
    Display min/max statistics for selected trace headers,
    similar to Seismic Unix 'sugethw' / 'surange' for specific keys.

    Parameters
    ----------
    stream : obspy Stream object
    *keys  : header key names using SU convention (e.g. 'fldr', 'sx', 'cdp')

    Return
    ------
    Selected header information

    Examples
    --------
    stream = read('data.su')
    get_header(stream, 'fldr', 'tracf', 'sx', 'gx')
    """
    import numpy as np

    # ── data key to obspy header field mapping ──────────────────────────────────
    data_to_obspy = {
        'tracl'  : 'trace_sequence_number_within_line',
        'tracr'  : 'trace_sequence_number_within_segy_file',
        'fldr'   : 'original_field_record_number',
        'tracf'  : 'trace_number_within_the_original_field_record',
        'ep'     : 'energy_source_point_number',
        'cdp'    : 'ensemble_number',
        'cdpt'   : 'trace_number_within_the_ensemble',
        'trid'   : 'trace_identification_code',
        'nvs'    : 'number_of_vertically_summed_traces_yielding_this_trace',
        'nhs'    : 'number_of_horizontally_stacked_traces_yielding_this_trace',
        'duse'   : 'data_use',
        'offset' : 'distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group',
        'gelev'  : 'receiver_group_elevation',
        'selev'  : 'surface_elevation_at_source',
        'sdepth' : 'source_depth_below_surface',
        'gdel'   : 'datum_elevation_at_receiver_group',
        'sdel'   : 'datum_elevation_at_source',
        'swdep'  : 'water_depth_at_source',
        'gwdep'  : 'water_depth_at_group',
        'scalel' : 'scalar_to_be_applied_to_all_elevations_and_depths',
        'scalco' : 'scalar_to_be_applied_to_all_coordinates',
        'sx'     : 'source_coordinate_x',
        'sy'     : 'source_coordinate_y',
        'gx'     : 'group_coordinate_x',
        'gy'     : 'group_coordinate_y',
        'counit' : 'coordinate_units',
        'ns'     : 'number_of_samples_in_this_trace',
        'dt'     : 'sample_interval_in_ms_for_this_trace',
        'cdpx'   : 'x_coordinate_of_ensemble_position_of_this_trace',
        'cdpy'   : 'y_coordinate_of_ensemble_position_of_this_trace',
        'iline'  : 'for_3d_poststack_data_this_field_is_for_in_line_number',
        'xline'  : 'for_3d_poststack_data_this_field_is_for_cross_line_number',
        'sp'     : 'shotpoint_number',
    }

    n_traces = len(stream)

    print(f"{'Header':<12} {'Min':>14} {'Max':>14}")
    print("-" * 42)

    for key in keys:
        key = key.strip()

        if key not in data_to_obspy:
            print(f"{key:<12} {'[unknown key]':>30}")
            continue

        field = data_to_obspy[key]

        try:
            if 'segy' in stream[0].stats:
                values = np.array([
                    getattr(tr.stats.segy.trace_header, field)
                    for tr in stream])
            elif 'su' in stream[0].stats:
                values = np.array([
                    getattr(tr.stats.su.trace_header, field)
                    for tr in stream])
            else:
                raise KeyError("Stream format not recognized as SEGY or SU.")
                
            print(f"{key:<12} {values.min():>14} {values.max():>14}")

        except AttributeError:
            print(f"{key:<12} {'[not found]':>30}")

    print("-" * 42)
    print(f"Number of traces: {n_traces}")

def extract_header(stream, key):
    """
    Extract selected trace headers.

    Parameters
    ----------
    stream  : obspy Stream object
    key     : header key names using SU convention (e.g. 'fldr', 'sx', 'cdp')

    Return
    ------
    Selected header

    Examples
    --------
    stream = read('data.su')
    fldr = extract_header(stream, 'fldr')
    """
    import numpy as np

    # ── Data key to obspy header field mapping ──────────────────────────────────
    data_to_obspy = {
        'tracl'  : 'trace_sequence_number_within_line',
        'tracr'  : 'trace_sequence_number_within_segy_file',
        'fldr'   : 'original_field_record_number',
        'tracf'  : 'trace_number_within_the_original_field_record',
        'ep'     : 'energy_source_point_number',
        'cdp'    : 'ensemble_number',
        'cdpt'   : 'trace_number_within_the_ensemble',
        'trid'   : 'trace_identification_code',
        'nvs'    : 'number_of_vertically_summed_traces_yielding_this_trace',
        'nhs'    : 'number_of_horizontally_stacked_traces_yielding_this_trace',
        'duse'   : 'data_use',
        'offset' : 'distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group',
        'gelev'  : 'receiver_group_elevation',
        'selev'  : 'surface_elevation_at_source',
        'sdepth' : 'source_depth_below_surface',
        'gdel'   : 'datum_elevation_at_receiver_group',
        'sdel'   : 'datum_elevation_at_source',
        'swdep'  : 'water_depth_at_source',
        'gwdep'  : 'water_depth_at_group',
        'scalel' : 'scalar_to_be_applied_to_all_elevations_and_depths',
        'scalco' : 'scalar_to_be_applied_to_all_coordinates',
        'sx'     : 'source_coordinate_x',
        'sy'     : 'source_coordinate_y',
        'gx'     : 'group_coordinate_x',
        'gy'     : 'group_coordinate_y',
        'counit' : 'coordinate_units',
        'ns'     : 'number_of_samples_in_this_trace',
        'dt'     : 'sample_interval_in_ms_for_this_trace',
        'cdpx'   : 'x_coordinate_of_ensemble_position_of_this_trace',
        'cdpy'   : 'y_coordinate_of_ensemble_position_of_this_trace',
        'iline'  : 'for_3d_poststack_data_this_field_is_for_in_line_number',
        'xline'  : 'for_3d_poststack_data_this_field_is_for_cross_line_number',
        'sp'     : 'shotpoint_number',
    }

    key = key.strip()
    field = data_to_obspy[key]

    if 'segy' in stream[0].stats:
        values = np.array([
            getattr(tr.stats.segy.trace_header, field)
            for tr in stream])
    elif 'su' in stream[0].stats:
        values = np.array([
            getattr(tr.stats.su.trace_header, field)
            for tr in stream])
    else:
        raise KeyError("Stream format not recognized as SEGY or SU.")

    return values

def extract_multiple_header(stream,*args):
    """
    Extract multiple trace headers.

    Parameters
    ----------
    stream : obspy Stream object
    *keys  : header key names using SU convention (e.g. 'fldr', 'sx', 'cdp')

    Return
    ------
    Selected headers

    Examples
    --------
    stream = read('data.su')
    fldr,tracf = extract_header(stream, 'fldr','tracf')    
    """
    return [extract_header(stream, x) for x in args]

####################################################################################

def mwigb(Data, scale=1, x=None, z=None, amx=None, axes=None,
               clr='k', title=None, xlabel=None, ylabel=None, trace_idx=None):
    """
    Plot wiggle trace of seismic gather.

    Parameters
    ----------
    Data   : np.ndarray (nt, ntraces) for single gather
             OR list/array of 2D arrays for multiple gathers
    scale  : wiggle amplitude scale factor
    x      : horizontal axis array OR list of arrays (one per gather)
    z      : vertical axis array (same for all gathers)
    amx    : amplitude normalisation value (default: mean of trace maxima)
    axes   : matplotlib axes object or array of axes (for external figure control)
    clr    : wiggle color (default 'k')
    title  : title
    xlabel : x axis label
    ylabel : y axis label

    Returns
    -------
    wiggle plot of seismic data/gather

    Examples
    --------
    # Single gather
    seis_mwigb(gather, scale=1.5, x=offset_vec, z=time_vec)

    # Multiple gathers
    seis_mwigb([gather1, gather2, gather3], scale=1.5,
                x=[off1, off2, off3], z=time_vec,
                title=['CDP 50', 'CDP 100', 'CDP 150'])
    """
    # ── Normalise inputs to always be a list ──────────────────────────────────
    if isinstance(Data, np.ndarray) and Data.ndim == 2:
        Data_list = [Data]
    else:
        Data_list = list(Data)

    n_panels = len(Data_list)

    # x can be single array or list of arrays
    if x is None:
        x_list = [np.arange(d.shape[1]) for d in Data_list]
    elif isinstance(x, np.ndarray) and x.ndim == 1:
        x_list = [x] * n_panels   # same x for all panels
    else:
        x_list = list(x)

    # title and xlabel as lists
    if title is None:
        title_list = [None] * n_panels
    elif isinstance(title, str):
        title_list = [title] * n_panels
    else:
        title_list = list(title)

    if xlabel is None:
        xlabel_list = [None] * n_panels
    elif isinstance(xlabel, str):
        xlabel_list = [xlabel] * n_panels
    else:
        xlabel_list = list(xlabel)

    # ── Create axes if not provided ───────────────────────────────────────────
    if axes is None:
        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 8), sharey=True)
        if n_panels == 1:
            axes = np.array([axes])
    elif not hasattr(axes, '__len__'):
        axes = np.array([axes])

    # ── Plot each panel ───────────────────────────────────────────────────────
    def _plot_single(Data, x, z, amx, axes, clr, title, xlabel, ylabel, trace_idx=None):

        nz, nx = Data.shape

        if z is None:
            z = np.arange(nz)

        trmx = np.abs(Data).max(axis=0)
        if amx is None:
            amx = np.mean(trmx)
        if amx == 0:
            amx = 1.0

        dx_arr = np.abs(np.diff(x))
        if len(dx_arr) == 0:   # single trace
            dx = 1.0
        else:
            dx = np.median(dx_arr)
        dz  = z[1] - z[0]

        Data_scaled = Data * dx / amx * scale

        if trace_idx is not None:
            x_single = x[trace_idx]
            x_min    = x_single - 2.0 * dx
            x_max    = x_single + 2.0 * dx
        else:
            x_min = x.min() - 2.0 * dx
            x_max = x.max() + 2.0 * dx
        z_min  = z.min() - dz
        z_max  = z.max() + dz
        zstart = z[0]

        axes.set_xlim([x_min, x_max])
        axes.set_ylim([z_min, z_max])
        axes.invert_yaxis()
        axes.xaxis.tick_top()
        axes.xaxis.set_label_position('top')

        trace_range = [trace_idx] if trace_idx is not None else range(nx)
        for i in trace_range:
            if trmx[i] == 0:
                continue

            tr = Data_scaled[:, i]
            s  = np.sign(tr)

            i1   = np.where(s[0:nz-1] != s[1:nz])[0]
            zadd = i1 + tr[i1] / (tr[i1] - tr[i1+1] + 1e-10)
            aadd = np.zeros(len(zadd))
            zpos = np.where(tr > 0)[0]

            if len(zpos) == 0:
                axes.plot(tr + x[i], z, color=clr, linewidth=0.5)
                continue

            z_stack = np.sort(np.hstack((zpos, zadd)))
            iz      = np.argsort(np.hstack((zpos, zadd)))
            aa      = np.hstack((tr[zpos], aadd))[iz]

            zb0 = 0.0  if tr[0]    > 0 else (zadd[0]    if len(zadd) > 0 else 0.0)
            zb1 = nz   if tr[nz-1] > 0 else (zadd.max() if len(zadd) > 0 else nz)

            zz  = np.hstack((zb0, z_stack, zb1, zb0))
            aa  = np.hstack((0,   aa,       0,   0))
            zzz = zstart + zz * dz - dz

            axes.plot(tr + x[i], z, color=clr, linewidth=0.5)
            axes.fill_between(aa + x[i], zzz, color=clr, linewidth=0.1, alpha=0.8)

        if title:
            axes.set_title(title, pad=15)
        if xlabel:
            axes.set_xlabel(xlabel)
        if ylabel:
            axes.set_ylabel(ylabel)

    # ── Loop over panels ──────────────────────────────────────────────────────────
    for idx in range(n_panels):
        _plot_single(
            Data      = Data_list[idx],
            x         = x_list[idx],
            z         = z,
            amx       = amx,
            axes      = axes[idx],
            clr       = clr,
            title     = title_list[idx],
            xlabel    = xlabel_list[idx],
            ylabel    = ylabel if idx == 0 else None,
            trace_idx = trace_idx
        )

    plt.tight_layout()
    return axes

def wiggle_plot(Data=None,x=None,z=None,axes=None,size_x=5,size_z=8,clr='k'):
    """
    Plot the wiggle trace of the seismic data

    Parameters
    ----------
    Data        : seismic data
    axes        : matplotlib axes (required for multiple plot)
    x           : horizontal axis
    z           : vertical axis (time or depth)
    size_x      : figsize for column
    size_y      : figsize for row
    clr         : set the edge color, ex: black=k, blue=b, red=r etc
                    (default is black)

    Return
    ------
    wiggle plot of seismic data/gather
    
    Examples
    --------
    for single plot:
    >> wiggle_plot(Data,x,z)

    for multiple plot:
    >> fig, axes = plt.subplots(1, 2, figsize=(10, 8))
    >> wiggle_plot(Data,x,z,axes[0])
    >> wiggle_plot(Data2,x,z,axes[1])

    References
    ----------
    Based on the book code: Processing Surface Seismic Reflection Data Using
    MATLAB by Wail A. Mousa & Abdullatif A. Al-Shuhail
    """
    
    import matplotlib.pyplot as plt
    import numpy as np

    nz,nx = Data.shape

    trmx = abs(Data).max(axis=0)
    amx = np.mean(trmx)

    if type(x) and type(z) == type(None):
        x = np.arange(0,nx)
        z = np.arange(0,nz)

    scale = 1

    if nx <= 1:
        print("Error: nx has to be more than 1")

    dx1 = abs(x[1:nx]-x[0:nx-1])
    dx = np.median(dx1)
    dz = z[1] - z[0]
    xmax = Data.max()
    xmin = Data.min()

    if scale == 0:
        scale = 1

    Data = Data*dx/amx
    Data = Data*scale

    x1 = x.min()-2.0*dx
    x2 = x.max()+2.0*dx

    z1 = z.min()-dz
    z2 = z.max()+dz

    zstart = z[0]

    if axes is None:
        fig, axes = plt.subplots(figsize=(size_x,size_z))

    axes.set_xlim([x1, x2])
    axes.set_ylim([z1, z2])
    axes.invert_yaxis()
    axes.xaxis.tick_top()

    for i in np.arange(0,nx):
        if trmx[i] != 0:
            tr = Data[:,i]
            s = np.sign(tr)
            i1 = min(np.where(s[0:nz-1] != s[1:nz]))

            zadd = i1 + tr[i1]/(tr[i1]-tr[i1+1]) #location with zero amplitude
            aadd = np.zeros([len(zadd)])

            zpos = min(np.where(tr > 0))
            z_stack = np.hstack((zpos,zadd))
            zz = np.sort(z_stack)
            iz = np.argsort(z_stack)
            aa = np.hstack((tr[zpos],aadd))
            aa = aa[iz]

            if tr[0] > 0:
                a0 = 0
                z0 = 1.00
            else:
                a0 = 0
                z0 = zadd[0]

            if tr[nz-1] > 0:
                a1 = 0
                z1 = nz
            else:
                a1 = 0
                z1 = zadd.max()

            zz = np.hstack((z0,zz,z1,z0))
            aa = np.hstack((a0,aa,a1,a0))

            zzz = zstart + zz*dz - dz

            axes.plot(tr+x[i], z, color=clr,linewidth=0.1)
            axes.fill_between(aa+x[i], zzz, color=clr,linewidth=0.1)

    return axes

def seis_plot(Data, x_axis=None, y_axis=None, mode=1, axes=None, 
             title=None, xlabel=None, ylabel=None, clip_style='percentile',clip_percentile=95):
    """
    Display seismic data as gray or coloured variable density.

    Parameters
    ----------
    Data            : np.ndarray (nt, ntraces) — time x traces
    x_axis          : 1D array — offset, CDP number, or trace number
    y_axis          : 1D array — time (ms) or depth axis
    mode            : 1 = gray, 2 = color (seismic)
    axes            : matplotlib axes (for subplots)
    title           : plot title
    xlabel          : x axis label
    ylabel          : y axis label
    clip_style      : 'max' or 'percentile'
    clip_percentile : percentile for amplitude clipping (default 95)

    Returns
    -------
    axes, im : matplotlib axes and image object (for colorbar)
    """
    if mode == 1:
        cmap = 'gray'
    else:
        cmap = 'seismic'

    if axes is None:
        fig, axes = plt.subplots(figsize=(10, 8))

    # Clip choice:
    if clip_style == 'percentile':
        clip = np.percentile(np.abs(Data), clip_percentile)
    else:
        clip = np.abs(Data).max()

    if x_axis is None or y_axis is None:
        axes.imshow(Data, cmap=cmap, interpolation='spline36',
                          vmin=-clip, vmax=clip, aspect='auto')
    else:
        axes.imshow(Data, cmap=cmap, interpolation='spline36',
                          vmin=-clip, vmax=clip,
                          extent=[x_axis.min(), x_axis.max(),
                                  y_axis.max(), y_axis.min()],
                          aspect='auto')

    axes.xaxis.tick_top()
    axes.xaxis.set_label_position('top')

    if title:
        axes.set_title(title, pad=15)
    if xlabel:
        axes.set_xlabel(xlabel)
    if ylabel:
        axes.set_ylabel(ylabel)

    return axes

def ampspec_plot(D_2d,D_2d_2nd=None,freqs=None,max_freq=150,
                label1=None,label2=None):
    """
    Calculates and plots the amplitude spectrum from frequency domain data.

    Parameters
    ----------
    D_2d        : 2D array of data in the frequency domain.
    D_2d_2nd    : 2D array of data in the frequency domain for comparison (optional)
    freqs       : 1D array of frequency vectors.
    max_freq    : Maximum frequency to display on the plot (default: 150).
    figsize     : Tuple indicating the width and height of the figure.

    Return
    ------
    Amplitude spectrum plot of the data

    Example
    -------
    ampspec_plot(Data_2d, freqs)

    """
    # 1. Calculate the amplitude spectrum
    amp_before = np.abs(D_2d).mean(axis=0)
    if D_2d_2nd is not None:
        amp_after = np.abs(D_2d_2nd).mean(axis=0)

    # 2. Filter for the desired frequency range (0 to max_freq)
    # Using (freqs >= 0) ensures we only grab positive frequencies
    pos_idx = (freqs >= 0) & (freqs <= max_freq)

    # 3. Plotting
    plt.figure(figsize=(10,4))
    plt.plot(freqs[pos_idx], amp_before[pos_idx], linewidth=1.5, color='k', label=label1)
    if D_2d_2nd is not None:
        plt.plot(freqs[pos_idx], amp_after[pos_idx], linewidth=1.5,color='r', label=label2)

    # 4. Styling and boundaries
    plt.xlim(0, max_freq)
    plt.title(f"Amplitude Spectrum (0 - {max_freq} Hz)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Mean Amplitude")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

def geom_plot(x1,y1,x2=None,y2=None,label1=None,label2=None,
              marker1=None,marker2=None,
              figsize=(10, 8),title=None):
    
    """
    Plot the geometry of the selected header

    Parameter
    ---------
    x1      : source/receiver location header for x-coordinate
    y1      : source/receiver location header for y-coordinate
    x2      : source/receiver location header for x-coordinate (optional)
    y2      : source/receiver location header for y-coordinate (optional)

    Return
    ------
    Geometry location of source/receiver

    Example
    -------
    geom_plot(sx,sy,gx,gy,'source','receiver',
                marker1='^',figsize=(10, 4),
                title='Source and Receiver Location')
    """
    fig, ax = plt.subplots(1, 1, constrained_layout=True,figsize=figsize)
    ax.scatter(x1, y1, c='red',marker=marker1, s=10, label=label1)
    if x2 is not None and y2 is not None:
        ax.scatter(x2, y2, c='blue', marker=marker2, s=10, label=label2)
    ax.grid(True, linestyle='--', linewidth=0.5, color='gray', alpha=0.7)
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    if title is not None:
        ax.set_title(title)
    ax.legend()
    plt.grid
    plt.tight_layout()
    plt.show()

def fold_plot(unique_keys, traces_per_keys, size_x=10, size_y=8, xlabel=None, 
                ylabel=None, title=None):
    """
    Plot the fold distribution for selected header.

    Parameters
    ----------
    unique_keys     :   
    traces_per_keys : 
    size_x          : figsize for column
    size_y          : figsize for row
    xlabel          : x label text
    ylabel          : y label text
    title           : title text

    Return
    ------
    Fold distribution graph for selected header.
    
    Example
    -------
    fold_plot(unique_cdps, traces_per_cdps, 
                xlabel='CDP Number', ylabel='Number of Traces (Fold)',
                title='CDP Fold Distribution')
    """
    plt.figure(figsize=(12, 4))
    plt.bar(unique_keys, traces_per_keys, width=0.8, color='steelblue')
    if xlabel != None:
        plt.xlabel(xlabel)
    if ylabel != None:
        plt.ylabel(ylabel)
    if title != None:
        plt.title(title)
    plt.tight_layout()
    plt.show()