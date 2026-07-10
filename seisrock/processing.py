import numpy as np
from math import floor
from numba import jit
######################################################################################
# DATA SORTING
def stream2shot(stream):
    """
    Build 3D shot gather from obspy Stream object.
    For other domain, use build_3d_gather.

    Parameters
    ----------
    stream          :  obspy Stream object, from obspy.read()

    Returns
    -------
    data_3d_sorted  :   sorted data
    unique_keys     :   1D array of unique key position
    traces_per_keys :   1D array of trace count per gather

    Example
    -------
    stream = read('data.su')
    data_shot = stream2shot(stream)

    """
    data_2d = np.array([tr.data for tr in stream])
    if 'segy' in stream[0].stats:
        fldr    = np.array([tr.stats.segy.trace_header.original_field_record_number for tr in stream])
        tracl   = np.array([tr.stats.segy.trace_header.trace_sequence_number_within_line for tr in stream])
    elif 'su' in stream[0].stats:
        fldr    = np.array([tr.stats.su.trace_header.original_field_record_number for tr in stream])
        tracl   = np.array([tr.stats.su.trace_header.trace_sequence_number_within_line for tr in stream])
    n_samples = len(stream[0].data)

    sort_order        = np.lexsort((tracl, fldr))
    sort_key          = fldr[sort_order]
    data_2d_sorted    = data_2d[sort_order, :]

    unique_keys    = np.unique(sort_key)
    n_keys         = len(unique_keys)
    traces_per_keys = np.array([np.sum(sort_key == o) for o in unique_keys])
    max_traces        = traces_per_keys.max()

    data_3d_sorted = np.zeros((n_keys, max_traces, n_samples), dtype=np.float32)

    for i, off in enumerate(unique_keys):
        indices = np.where(sort_key == off)[0]
        for k, idx in enumerate(indices):
            data_3d_sorted[i, k, :] = data_2d_sorted[idx, :]

    return data_3d_sorted, unique_keys, traces_per_keys

def sort2shot_old(stream, mode):
    """
    Build 3D array from sorted stream.
    Depreceated, please use stream2shot instead.

    Parameters
    ----------
    mode        : 1D array of the primary sort value (sx for shot, gx for receiver)

    Return
    ------
    data        : data sorted in selected keys
    unique_keys : vector of selected keys

    Example
    -------
    data_shot,rcv_trace_num = sort_stream(stream,mode='shot')
    data_rcv,src_trace_num = sort_stream(stream,mode='receiver')
    """

    # Get the headers:
    sx      = np.array([tr.stats.su.trace_header.source_coordinate_x for tr in stream])
    gx      = np.array([tr.stats.su.trace_header.group_coordinate_x for tr in stream])
    offsets = gx - sx
    n_samples = len(stream[0].data)

    if mode == 'shot':
        # ── Sort into shot gather ────────────────────────────────────────────────
        sort_shot = np.lexsort((offsets, sx))   # primary = sx, secondary = offset
        stream_sorted     = [stream[i]    for i in sort_shot]
        sort_key         = sx[sort_shot]
    elif mode == 'receiver':
        # ── Sort into receiver gather ────────────────────────────────────────────
        sort_recv = np.lexsort((offsets, gx))   # primary = gx, secondary = offset
        stream_sorted     = [stream[i]    for i in sort_recv]
        sort_key         = gx[sort_recv]
    else:
        raise ValueError("mode must be 'shot' or 'receiver'")

    unique_keys = np.unique(sort_key)
    n_gathers   = len(unique_keys)
    traces_per_gather   = np.array([np.sum(sort_key == k) for k in unique_keys])
    max_traces    = traces_per_gather.max()

    data_sort = np.zeros((n_gathers, max_traces, n_samples), dtype=np.float32)

    for i, key in enumerate(unique_keys):
        indices = np.where(sort_key == key)[0]
        for k, idx in enumerate(indices):
            data_sort[i, k, :] = stream_sorted[idx].data

    return data_sort,unique_keys

def sort2cdp(stream):
    """
    Load CDP array from sorted stream.
    Convert any sorted data into CDP.
    Depreceated, please use stream2shot instead.

    Examples:
    data_cdp, cdp_values, unique_cdps, fold_list, offsets = sort_cdp(stream)
    """

    # Get the header from stream:
    n_samples = stream[0].stats.npts
    sx = np.array([tr.stats.su.trace_header.source_coordinate_x for tr in stream])
    gx = np.array([tr.stats.su.trace_header.group_coordinate_x for tr in stream])
    offsets = gx - sx

    cdp_midpoint = (sx + gx) / 2
    unique_gx = np.unique(gx)
    receiver_interval = np.min(np.diff(unique_gx))  # replace with your actual value
    cdp_bin_spacing = receiver_interval / 2

    # Assign each trace to nearest CDP bin
    cdp_values = np.round((cdp_midpoint - cdp_midpoint.min()) / 
                            cdp_bin_spacing).astype(int)+1
    # Assign CDP number: integer index starting from 1
    cdp_numbers = np.round(cdp_midpoint / cdp_bin_spacing).astype(int) +1

    # Sort all traces by CDP first, then offset within each CDP
    # inner sort = offsets, outer sort = cdp
    sort_order = np.lexsort((offsets, cdp_values))

    # Apply sort to stream and arrays
    stream          = [stream[i] for i in sort_order]
    sx              = sx[sort_order]
    gx              = gx[sort_order]
    cdp_values      = cdp_values[sort_order]
    cdp_offsets     = offsets[sort_order]

    # Plot the cdp:
    unique, counts = np.unique(cdp_numbers, return_counts=True)
    print(f"Total CDPs: {len(unique)}")
    print(f"Min fold: {counts.min()}, Max fold: {counts.max()},Mean fold: {counts.mean():.1f}")

    # Get unique CDPs and define dimensions
    unique_cdps = np.unique(cdp_values)
    n_cdp = len(unique_cdps)
    max_fold = max(np.sum(cdp_values == cdp) for cdp in unique_cdps)

    # Build padded 3D array (cdp, fold, samples)
    data_cdp = np.zeros((n_cdp, max_fold, n_samples), dtype=np.float32)
    for i, cdp in enumerate(unique_cdps):
        traces = [stream[j].data for j in np.where(cdp_values == cdp)[0]]
        for k, tr in enumerate(traces):
            data_cdp[i, k, :] = tr      

    # Build fold list for all CDPs
    fold_list = np.array([np.sum(cdp_values == cdp) for cdp in unique_cdps])

    return data_cdp,cdp_values,unique_cdps,fold_list,cdp_offsets

def stream2sort(stream,mode='shot'):
    """
    sort the data into respective choosen gather
    Depreceated, please use stream2shot instead.
    """

    if mode in ('shot','receiver'):
        data_sort,unique_keys = sort2shot_old(stream,mode)
        return data_sort,unique_keys
    elif mode == 'cdp':
        data_cdp,cdp_values,unique_cdps,fold_list,cdp_offsets = sort2cdp(stream)
        return data_cdp,cdp_values,unique_cdps,fold_list,cdp_offsets
    else:
        raise ValueError(f"mode must be 'shot', 'receiver', or 'cdp', got '{mode}'")

def get_cdp_values(sx,gx):
    """
    Calculate the cdp values from sx and gx:

    Parameter
    ---------
    sx          :   1D array of source positions (original order)
    gx          :   1D array of receiver positions (original order)

    Returns
    -------
    cdp_values  :   1D array of cdp grouping
    """
    cdp_midpoint = (sx + gx) / 2
    unique_gx = np.unique(gx)
    receiver_interval = np.min(np.diff(unique_gx))  # replace with your actual value
    cdp_bin_spacing = receiver_interval / 2

    # Assign each trace to nearest CDP bin
    cdp_values = np.round((cdp_midpoint - cdp_midpoint.min()) / 
                            cdp_bin_spacing).astype(int)+1

    return cdp_values

def flatten_3d(data_3d, init_keys, n_traces, n_samples):
    """
    Flatten any 3D gather array back to 2D in original trace order.

    Parameters
    ----------
    data_3d     :   np.ndarray (n_groups, max_fold, nt)
    init_keys   :   1D array (n_traces,) — group key per trace, original order
                    e.g. cdp_values for CDP, fldr for shot, tracf for receiver
    n_traces    :   total number of traces
    n_samples   :   nt

    Returns
    -------
    data_2d     :   np.ndarray (n_traces, nt) — original trace order restored
    """
    unique_keys = np.unique(init_keys)
    data_2d     = np.zeros((n_traces, n_samples), dtype=np.float32)

    for i, key in enumerate(unique_keys):
        indices = np.where(init_keys == key)[0]
        fold    = data_3d.shape[1]   # max_fold dimension
        for k, orig_idx in enumerate(indices):
            if k < fold:
                data_2d[orig_idx, :] = data_3d[i, k, :]

    return data_2d

def build_3d_gather(data_2d, primary_key, secondary_key, n_samples):
    """
    Group 2D data (n_traces, nt) into 3D array (ngroup, max_fold, nt)
    based on a grouping key.

    Parameters
    ----------
    data_2d         :   np.ndarray (n_traces, nt) — original trace order restored
    primary_keys    :   domain to sort
    secondary_keys  :   secondary domain to sort
    n_samples       :   nt

    Returns
    -------
    data_3d_sorted  :   sorted data
    unique_keys     :   1D array of unique key position
    traces_per_keys :   1D array of trace count per gather

    Example
    -------
    data_shot,unique_shot,trace_per_shot = build_3d_gather(data_2d, fldr, 
                                                            tracl, n_samples)

    """

     # Primary = offset, secondary = fldr (shot order within each offset)
    sort_order        = np.lexsort((secondary_key, primary_key))
    sort_key          = primary_key[sort_order]
    data_2d_sorted    = data_2d[sort_order, :]

    unique_keys    = np.unique(sort_key)
    n_keys         = len(unique_keys)
    traces_per_keys = np.array([np.sum(sort_key == o) for o in unique_keys])
    max_traces        = traces_per_keys.max()

    data_3d_sorted = np.zeros((n_keys, max_traces, n_samples), dtype=np.float32)

    for i, off in enumerate(unique_keys):
        indices = np.where(sort_key == off)[0]
        for k, idx in enumerate(indices):
            data_3d_sorted[i, k, :] = data_2d_sorted[idx, :]

    return data_3d_sorted, unique_keys, traces_per_keys

def sort2gather(data_3d,init_keys,primary_keys,secondary_keys,n_traces,n_samples):
    """
    Sort the gather.

    Parameter
    ---------
    data_3d         :   np.ndarray (ngroup, max_fold, nt)
    init_keys       :   initial key domain - original trace order ex: fldr,cdp..
    primary_keys    :   domain to sort
    secondary_keys  :   secondary domain to sort
    n_traces        :   total number of traces
    n_samples       :   nt

    Return
    ------
    data_3d_sort    :   np.ndarray (ngroup, max_fold, nt)
    unique_keys     :   1D array of unique key position
    traces_per_keys :   1D array of trace count per gather

    Example
    -------
    data_cdp, unique_cdps, traces_per_cdp = sort2gather(data_shot,
                                                fldr,cdp,offsets,n_traces,
                                                n_samples)
    """
    # ── Step 1: Flatten data_3d back to 2D (n_traces, nt) ───────────────────
    # Reconstruct original trace order using key_values
    data_2d = flatten_3d(data_3d, init_keys, n_traces, n_samples)

    # ── Step 3: Build 3D array ────────────────────────────────────────────────
    data_3d_sort,unique_keys, traces_per_keys = build_3d_gather(data_2d, 
                                                                primary_keys, 
                                                                secondary_keys, 
                                                                n_samples)
    
    return data_3d_sort, unique_keys, traces_per_keys

def extract_gather(data_3d, unique_keys, traces_per_keys,cdp_values,
                   offsets,idx,scalco=None):
    """
    Extract single gather from the data based on selection.

    Parameter
    ---------
    data_3d         :   data in 3d
    unique_keys     :   1D array of unique key position
    traces_per_keys :   1D array of trace count per gather
    idx             :   gather location to extract

    Return
    ------
    gather          : selected gather   
    """

    if scalco == None:
        scalco = 1
    
    num_idx     = np.where(unique_keys == idx)[0][0]
    fold        = traces_per_keys[num_idx]
    mask        = cdp_values == idx
    offset_vec  = offsets[mask] / scalco 
    gather      = data_3d[num_idx, :fold, :]

    return gather,offset_vec,fold


def extract_gather_old(data_3d, cdp_target, unique_cdps, fold_list,
                    cdp_values, offsets, scalco=1000.0):
    """
    Extract a single CDP gather from a 3D array.
    Depreceated, please use extract_gather instead.

    Parameters
    ----------
    data_3d      : np.ndarray (ncdp, max_fold, nt)
    cdp_target   : CDP number to extract
    unique_cdps  : 1D array of unique CDP numbers
    fold_list    : 1D array of fold per CDP
    cdp_values   : 1D array of CDP number per trace
    offsets      : 1D array of offsets per trace (in original units)
    scalco       : coordinate scalar to convert offsets to metres (default 1000)

    Returns
    -------
    gather     : np.ndarray (nt, fold) — ready for plot_wiggle or seis_nmo
    offset_vec : 1D array of offsets in metres
    fold       : int, number of valid traces
    """
    import numpy as np

    cdp_idx    = np.where(unique_cdps == cdp_target)[0]

    if len(cdp_idx) == 0:
        raise ValueError(f"CDP {cdp_target} not found. "
                         f"Valid range: {unique_cdps.min()} to {unique_cdps.max()}")

    cdp_idx    = cdp_idx[0]
    fold       = fold_list[cdp_idx]
    gather     = data_3d[cdp_idx, :fold, :]     # (nt, fold)
    mask       = cdp_values == cdp_target
    offset_vec = offsets[mask] / scalco            # convert to metres

    return gather, offset_vec, fold

def seis_gain(Data,taxis,pwr,tpow=0,cond="apply"):
    """
    Perform indepedent amplitude correction for seismic traces.

    Parameter
    ---------      
    Data    :   seismic shot gather(s)
    t       :   the time axis values
    pow     :   the power
    tpow    :   is 0 for the power of time correction or 1 for exponential 
                gain function correction
    cond    :   apply or remove gain, "apply" or "remove"
    
    Return
    ------        
    Dgain   :   the amplitude corrected data
    
    Examples
    --------
    dgain   :   seis_gain(Data,t,pwr,tpow)   
    """
    
    import numpy as np
    
    nx,nt = Data.shape
    dgain = np.zeros((nx,nt))

    if cond == "apply":
        if tpow == 0:
            taxis = taxis**pwr
        elif tpow == 1:
            taxis = np.exp(taxis**pwr)
        for i in range(nx):
            dgain[i,:] = np.multiply(Data[i,:],taxis,
                                  out=np.zeros_like(Data[i,:]),where=taxis!=0)
    elif cond == "remove":
        if tpow == 0:
            taxis = taxis**pwr
        elif tpow == 1:
            taxis = np.exp(taxis**pwr)
        for i in range(nx):
            dgain[i,:] = np.divide(Data[i,:],taxis,
                                  out=np.zeros_like(Data[i,:]),where=taxis!=0)
            
    return dgain

def agc_gain(Data,dt,agc_gate,opt=1):
    """
    Gain a group of traces using AGC

    Parameter
    ---------
    data     :  seismic shot gathers or traces in 2d
    dt       :  time sampling interval in seconds
    agc_gate :  length of agc gate in seconds
    opt      :  Normalization option
                0 = no normalization
                1 = normalize each trace by amplitude
                2 = normalize each trace by rms value

    Return
    ------
    dgain    :   shot gather/traces after application of gain function
    """
    
    import numpy as np
    from scipy import signal
    
    nx,nt = Data.shape
    
    L = agc_gate/dt+1
    L = np.floor(L/2)
    h = signal.windows.triang(2*L+1)
    dgain = np.zeros((nx,nt))
    
    for k in np.arange(0,nx-1):
        aux = Data[k,:]
        e = aux**2
        rms = np.sqrt(signal.fftconvolve(e,h,mode='same'))
        epsi = 1.e-10*max(rms)
        op = rms/(rms**2+epsi)
        dgain[k,:] = Data[k,:]*op                # no normalization
        
    if opt == 1:                                # normalize by amplitude
        for k in np.arange(0,nx-1):
            aux = dgain[k,:]
            amax = max(abs(aux))
            dgain[k,:] = dgain[k,:]/amax
    elif opt == 2:                              # normalize by rms
        for k in np.arange(0,nx-1):
            aux = dgain[k,:]
            amax = np.sqrt(sum(aux**2)/nt)
            dgain[k,:] = dgain[k,:]/amax
            
    return dgain

# def gaussian_weights(wagc):
#     """Gaussian window matching suagc.c — half-width wagc samples."""
#     EPS = 3.8090232        # same constant as suagc source
#     u   = EPS / wagc
#     usq = u * u
#     w = np.zeros(wagc)
#     w[0] = 1.0
#     for i in range(1, wagc):
#         w[i] = np.exp(-usq * i * i)
#     return w

# def agc_gaussian(Data, agc_gate, dt):
#     """
#     Parameters
#     ----------
#     Data     : 2-D array, shape (nt, nx)
#     agc_gate : float — AGC window in seconds (e.g. 0.5)
#     dt       : float — sample interval in seconds (e.g. 0.002)
#     """
#     wagc = max(1, int(agc_gate / dt))   # ← convert to samples, never 0
#     nx = Data.shape[0]
#     w    = gaussian_weights(wagc)
#     dgain = np.zeros_like(Data)

#     for k in range(nx):
#         d2 = Data[k,:] ** 2
#         s  = d2.copy()
#         for j in range(1, wagc):
#             wj = w[j]
#             s[j:]  += wj * d2[:-j]
#             s[:-j] += wj * d2[j:]

#         mask = s > 0.0
#         dgain[k,mask] = Data[k,mask] / np.sqrt(s[mask])

#     return dgain

###################################################################################
# VELOCITY AND NORMAL MOVEOUT

def vint2vrms_2d(vint, dz, dt, nt):
    """
    Convert 2D interval velocity model (depth, cdp) to 2D RMS velocity (time, cdp).
    Integrates directly on depth samples using TWT as weights
    
    Parameters
    ----------
    vint        : np.ndarray (nz, ncdp), interval velocity in depth domain
    dz          : depth sampling interval in metres
    dt          : time sampling interval in seconds
    nt          : number of seismic time samples

    Returns
    -------
    vrms_2d : np.ndarray (nt, ncdp) — RMS velocity on seismic time axis
    
    Modified from the following work:
    https://gist.github.com/fwrnke/9003923cbb7b3941c2b01c6ecfbd7206
    https://pygeopressure.readthedocs.io/en/latest/api/pygeopressure.velocity.html
    """
    from scipy.interpolate import interp1d

    nz, ncdp = vint.shape

    # ── Step 1: Build TWT axis from first CDP column ──────────────────────────
    twt    = np.zeros(nz)
    v_ref  = vint[:, 0]
    for iz in range(1, nz):
        twt[iz] = twt[iz-1] + 2.0 * dz / v_ref[iz-1] * 1000   # ms

    # ── Step 2: Convert interval to RMS (int2rms logic) ───────────────────────
    twt_s   = np.atleast_2d(twt).T / 1000    # ms to seconds, shape (nz, 1)
    vrms_depth        = np.ones_like(vint)
    vrms_depth[0,:]  = vint[0,:]

    for i in range(1, vint.shape[0]):
        vrms_depth[i, :] = np.sqrt(
            (vint[i,:]**2 * (twt_s[i] - twt_s[i-1]) 
             + vrms_depth[i-1,:]**2 * twt_s[i-1]) / twt_s[i]
        )

    # ── Step 3: Interpolate onto seismic time axis ────────────────────────────
    ti_ms   = np.arange(nt) * dt * 1000      # seismic time axis in ms
    vrms_2d = np.zeros((nt, ncdp))

    for icdp in range(ncdp):
        interp_fn          = interp1d(twt, vrms_depth[:, icdp],
                                      kind='linear',
                                      bounds_error=False,
                                      fill_value=(vrms_depth[0, icdp],
                                                  vrms_depth[-1, icdp]))
        vrms_2d[:, icdp]   = interp_fn(ti_ms)

    return vrms_2d

def vint2rms2d_old(vel_model, dz, dt, nt):
    """
    Convert 2D interval velocity model (depth, cdp) to 2D RMS velocity (time, cdp).
    Calculates RMS by summing v²·dt over all depth samples up to time t.
    Integrates in time domain after converting depth to TWT.
    Use vint2vrms_2d for more accurate and standard approach.

    Parameters
    ----------
    vel_model : np.ndarray (nz, ncdp) — interval velocity in depth domain
    dz        : depth sampling interval in metres
    dt        : time sampling interval in seconds
    nt        : number of time samples

    Returns
    -------
    vrms_2d : np.ndarray (nt, ncdp) — RMS velocity in time domain
    """
    nz, ncdp = vel_model.shape
    vrms_2d  = np.zeros((nt, ncdp))

    for icdp in range(ncdp):
        v_interval = vel_model[:, icdp].ravel()

        # ── Build two-way time at each depth sample ────────────────────────
        twt    = np.zeros(nz)
        for iz in range(1, nz):
            twt[iz] = twt[iz-1] + 2.0 * dz / v_interval[iz-1]

        dtwt = np.diff(twt, prepend=0.0)   # two-way time thickness per layer

        # ── Compute RMS velocity at each time sample ───────────────────────
        ti = np.arange(nt) * dt

        for it, t in enumerate(ti):
            if t == 0:
                vrms_2d[it, icdp] = v_interval[0]
                continue

            mask = twt <= t
            if not np.any(mask):
                vrms_2d[it, icdp] = v_interval[0]
                continue

            numerator = np.sum(v_interval[mask]**2 * dtwt[mask])
            vrms_2d[it, icdp] = np.sqrt(numerator / t)

        # ── Forward fill any isolated zeros ───────────────────────────────
        for it in range(1, nt):
            if vrms_2d[it, icdp] == 0:
                vrms_2d[it, icdp] = vrms_2d[it-1, icdp]

    return vrms_2d

def build_vrms(dt, nt, interval_velocities, layer_depths):
    """
    Convert depth-domain interval velocities to time-domain RMS velocity.
    Build rms velocities based on pick location (interval velocity time, layer depth)

    Parameters
    ----------
    dt                  : sample interval in seconds
    nt                  : number of time samples
    interval_velocities : list of interval velocities e.g. [1500, 2000, 2500, 3000]
    layer_depths        : list of layer top depths e.g. [0, 400, 800, 1200]
                          last layer extends to zmax

    Returns
    -------
    vrms_profile : 1D array (nt,) — RMS velocity at each time sample
    tnmo         : 1D array — two-way times at each layer boundary
    vnmo         : 1D array — RMS velocity at each layer boundary (for NMO picking)
    """

    # ── 1. Compute two-way time at each layer boundary ────────────────────────
    layer_depths = np.array(layer_depths, dtype=float)
    velocities   = np.array(interval_velocities, dtype=float)

    # Layer thicknesses
    n_layers     = len(velocities)
    layer_tops   = layer_depths
    layer_bots   = np.append(layer_depths[1:], layer_depths[-1] * 2)

    thicknesses  = np.zeros(n_layers)
    for i in range(n_layers - 1):
        thicknesses[i] = layer_depths[i+1] - layer_depths[i]
    # Last layer: extend enough to cover full time range
    max_depth    = np.max(velocities) * (nt * dt / 2) + layer_depths[-1]
    thicknesses[-1] = max_depth - layer_depths[-1]

    # Two-way time per layer
    twt_per_layer = 2 * thicknesses / velocities

    # Cumulative two-way time at each boundary
    boundary_times = np.concatenate(([0], np.cumsum(twt_per_layer)))

    # ── 2. Build vrms at each time sample ─────────────────────────────────────
    ti           = np.arange(nt) * dt
    vrms_profile = np.zeros(nt)

    for it, t in enumerate(ti):
        if t == 0:
            vrms_profile[it] = velocities[0]
            continue

        numerator = 0.0
        t_accum   = 0.0

        for i in range(n_layers):
            t_top = boundary_times[i]
            t_bot = boundary_times[i + 1]

            # How much of this layer's time falls within [0, t]
            dt_in_layer = min(t, t_bot) - t_top
            dt_in_layer = max(dt_in_layer, 0.0)

            numerator += velocities[i]**2 * dt_in_layer
            t_accum   += dt_in_layer

            if t_accum >= t:
                break

        vrms_profile[it] = np.sqrt(numerator / t)

    # ── 3. RMS velocity at each layer boundary (for NMO input) ────────────────
    tnmo = boundary_times[1:-1]   # exclude t=0 and last extended boundary
    vnmo = np.array([vrms_profile[min(int(t/dt), nt-1)] for t in tnmo])

    return vrms_profile, tnmo, vnmo

@jit(nopython=True, fastmath=True, nogil=True)
def nmo_fwd(data,taxis,haxis,nt,nh,vels_rms,max_stretch):
    dnmo = np.zeros_like(data)
    ot = taxis[0]
    dt = taxis[1] - taxis[0]
    nt = len(taxis)
    nh = len(haxis)

    for ih in range(nh):          # range instead of prange
        h = haxis[ih]
        for it0 in range(nt):
            t0   = taxis[it0]
            vrms = vels_rms[it0]

            tx = np.sqrt(t0**2 + (h / vrms) ** 2)

            if max_stretch is not None and t0 > 0:
                stretch = (tx - t0) / t0
                if stretch > max_stretch / 100:
                    continue

            it_frac  = (tx - ot) / dt
            it_floor = floor(it_frac)
            it_ceil  = it_floor + 1
            w        = it_frac - it_floor

            if 0 <= it_floor and it_ceil < nt:
                dnmo[ih, it0] = (1 - w) * data[ih, it_floor] + w * data[ih, it_ceil]
    return dnmo

def apply_nmo(data,taxis,haxis, vnmo, tnmo=None, max_stretch=50):
    from scipy.interpolate import interp1d
    nt = len(taxis)
    nh = len(haxis)
    dt = taxis[1] - taxis[0]

    # Get the vrms for single vel, or pick rms
    if np.isscalar(vnmo):
        vi = np.ones(nt) * vnmo
    elif len(vnmo) == nt:
        vi = vnmo                          # already full profile
    else:
        t1 = np.hstack((0, tnmo, (nt-1)*dt))
        v1 = np.hstack((vnmo[0], vnmo, vnmo[-1]))
        vi = interp1d(t1, v1, kind='linear')(taxis)

    dnmo = nmo_fwd(data,taxis,haxis,nt,nh,vi,max_stretch)

    return dnmo

def seis_stack(data_nmo,unique_cdp,traces_per_cdp,nt):
    """
    Perform stacking for CDP gathers.

    Parameters
    ----------
    data_nmo        :   np.ndarray (ncdp, max_fold, nt) — NMO corrected data
    unique_cdp      :   1D array of unique CDP numbers
    traces_per_cdp  :   1D array of fold per CDP
    nt              :   number of seismic time samples

    Returns
    -------
    Dstack   : np.ndarray (nt, ncdp) — stacked seismic section
    """
    ncdp = len(unique_cdp)
    Dstack = np.zeros((ncdp,nt))
    for idx in range(ncdp):
        nidx    =   unique_cdp[idx]
        num_idx =   np.where(unique_cdp == nidx)[0][0]
        fold    =   traces_per_cdp[num_idx]
        gather  =   data_nmo[num_idx, :fold, :]
        Dstack[idx,:] = np.sum(gather, axis=0)
    return Dstack

#####################################################################################
# FREQUENCY DOMAIN PROCESSING
import pylops

def seis_fft1d(data_2d,nx,nt,nfft=None,dt=0.001,mode='forward'):
    """
    Apply one dimensional FFT to 2D data.
    Convert time-offset data into frequency-offset, and vice versa

    data_2d     : np.ndarray (nx,nt) -- time domain for forward transform
                  np.ndarray (nx,nfft) -- freq domain for inverse transform
    nx          : number of seismic spatial samples
    nt          : number of seismic time samples
    nfft        : number of data point in FFT, must be larger than nt
    dt          : sample interval in seconds
    mode        : 'forward' for forward transform, convert to frequence,offset
                  'inverse' for inverse transform, convert to time, offset

    Return
    ------
    freq        : Frequency vector
    D_2d        : np.ndarray (nx,nfft) -- 2D data in frequency domain
    dinv        : np.ndarray (nx,nt) -- 2D data in time domain
    """

    if nfft is None:
        nfft = int(2 ** np.ceil(np.log2(nt)))

    FFTop = pylops.signalprocessing.FFT(dims=(nx, nt), axis=1,
                                         nfft=nfft, sampling=dt)
    
    freqs = FFTop.f   # shape: (nfft,)

    if mode == 'forward':
        # Forward transform
        D_fft = FFTop * data_2d.ravel()
        D_2d = D_fft.reshape(nx, nfft)
        return D_2d,freqs
    elif mode == 'inverse':
        # Adjoint = inverse for FFT
        D_fft =  data_2d.reshape(nx*nfft)
        dinv = FFTop.H * D_fft
        dinv = FFTop / D_fft
        dinv = np.real(dinv).reshape(nx, nt)
        return dinv,freqs

def bandpass_mask(freqs, f_low, f_high=None, taper_width=5.0):
    """
    freqs       : get from FFTop.f array
    f_low       : low cut frequency (Hz) — removes below this
    f_high      : high cut frequency (Hz) — removes above this (optional)
    taper_width : transition width in Hz (default 5 Hz)

    Return
    ------
    mask        :   Band-pass filter

    Example
    -------
    mask = bandpass_mask(freqs, f_low=15.0,f_high=90.0, taper_width=10.0)
    D_filtered = D_2d * mask[np.newaxis,:]
    """
    mask = np.zeros(len(freqs))

    for i, f in enumerate(freqs):
        f = abs(f)  # handle negative frequencies

        # Low cut taper (f_low to f_low+taper_width → 0 to 1)
        if f_low is not None:
            if f < f_low:
                mask[i] = 0.0
            elif f < f_low + taper_width:
                t = (f - f_low) / taper_width
                mask[i] = 0.5 * (1 - np.cos(np.pi * t))  # cosine ramp up
            else:
                mask[i] = 1.0

        # High cut taper (f_high-taper_width to f_high → 1 to 0)
        if f_high is not None:
            if f > f_high:
                mask[i] = 0.0
            elif f > f_high - taper_width:
                t = (f_high - f) / taper_width
                mask[i] = min(mask[i], 0.5 * (1 - np.cos(np.pi * t))) 

    return mask

def bandpass_filt(data_2d,f_low,f_high=None,taper_width=5.0,nfft=None,dt=0.001):
    """
    Apply bandpass filter
    """
    nx,nt = data_2d.shape

    if nfft == None:
        nfft = int(2 ** np.ceil(np.log2(nt)))

    # Apply one dimensional fft to 2d data
    D_2d, freqs = seis_fft1d(data_2d,nx,nt,nfft,dt,'forward')

    # Generate the filter mask and apply to the 2D data
    mask = bandpass_mask(freqs, f_low, f_high, taper_width)
    D_filtered = D_2d * mask[np.newaxis,:]

    # Convert back the 2D data to time domain, 2d
    d_filtered, freqs = seis_fft1d(D_filtered,nx,nt,nfft,dt,'inverse')

    return d_filtered, D_filtered

def seis_fft2d(data_2d,nx,nt,nfft=None,dx=1,dt=0.001,mode='forward'):
    """
    Apply two dimensional FFT to 2D data
    Convert time-offset data to frequency-wavenumber data, vice versa

    data_2d     : np.ndarray (nx,nt) -- time-offset domain for forward transform
                  np.ndarray (nfft,nfft) -- freq-wavn domain for inverse transform
    nx          : number of seismic spatial samples
    nt          : number of seismic time samples
    nfft        : number of data point in FFT, must be larger than nt
    dt          : sample interval in seconds
    mode        : 'forward' for forward transform, convert to frequence,offset
                  'inverse' for inverse transform, convert to time, offset

    Return
    ------
    D_2d        : np.ndarray (nfft,nfft) -- 2D data in frequency-wavenumber domain
    dinv        : np.ndarray (nx,nt) -- 2D data in time-offset domain
    """

    if nfft is None:
        nfft = int(2 ** np.ceil(np.log2(nt)))

    FFTop = pylops.signalprocessing.FFT2D(
                    dims=(nx, nt), nffts=(nfft, nfft), sampling=(dx, dt))
    freqs   = FFTop.f1
    wavenum = np.fft.fftshift(FFTop.f2)

    if mode == 'forward':
        # Forward transform
        D_fft = FFTop * data_2d.ravel()
        D_2d = D_fft.reshape(nfft, nfft)
        return D_2d,freqs,wavenum
    elif mode == 'inverse':
        # Adjoint = inverse for FFT
        D_fft =  data_2d.reshape(nfft*nfft)
        dinv = FFTop.H * D_fft
        dinv = FFTop / D_fft
        dinv = np.real(dinv).reshape(nx, nt)
        return dinv,freqs,wavenum
    
# def seis_fft2dv2(data_2d,nt,nx,dx=1,dt=0.001,mode='forward'):
#     """
#     This is to apply the fkfilter_vel
#     Apply two dimensional FFT to 2D data
#     Convert time-offset data to frequency-wavenumber data, vice versa

#     data_2d     : np.ndarray (nx,nt) -- time-offset domain for forward transform
#                   np.ndarray (nfft,nfft) -- freq-wavn domain for inverse transform
#     nx          : number of seismic spatial samples
#     nt          : number of seismic time samples
#     nfft        : number of data point in FFT, must be larger than nt
#     dt          : sample interval in seconds
#     mode        : 'forward' for forward transform, convert to frequence,offset
#                   'inverse' for inverse transform, convert to time, offset

#     Return
#     ------
#     D_2d        : np.ndarray (nfft,nfft) -- 2D data in frequency-wavenumber domain
#     dinv        : np.ndarray (nx,nt) -- 2D data in time-offset domain
#     """

#     # ── Forward FFT ────────────────────────────────────────────────────────────
#     FFTop = pylops.signalprocessing.FFT2D(
#         dims           = (nt, nx),
#         sampling       = (dt, dx),
#         real           = False,
#         fftshift_after = (False, True),
#         engine         = 'numpy'
#     )

#     freqs   = FFTop.f1
#     wavenum = np.fft.fftshift(FFTop.f2)

#     if mode == 'forward':
#         # Forward transform
#         D_2d = (FFTop * data_2d.ravel()).reshape(FFTop.dimsd)
#         return D_2d,freqs,wavenum
#     elif mode == 'inverse':
#         # Adjoint = inverse for FFT
#         dinv = np.real(FFTop.H * data_2d.ravel()).reshape(nt, nx)
#         return dinv,freqs,wavenum
# def build_fkmask2(data_FK,freqs,wavenum, vmin=None, vmax=None,taper_width=5,
#                   pass_region='above'):
#     nf, nk  = data_FK.shape
#     # fk_spectrum = np.abs(FK)
#     # ── Build velocity mask ────────────────────────────────────────────────────
#     # Apparent velocity: v = f / k
#     # On the FK plane, a velocity line is f = v * k 
#     # Broadcasting: freqs (nf,1) and wavenum (1,nk)
#     F = freqs[:, np.newaxis]               # (nf, 1)
#     K = wavenum[np.newaxis, :]             # (1, nk)

#     # Avoid division by zero at k=0
#     with np.errstate(divide='ignore', invalid='ignore'):
#         apparent_vel = np.abs(F / (K + 1e-10))   # (nf, nk) in m/s

#     # At k=0 (zero wavenumber), apparent velocity is infinite — always pass
#     k_zero = np.argmin(np.abs(wavenum))
#     apparent_vel[:, k_zero] = np.inf

#     # ── Mask logic ────────────────────────────────────────────────────────────
#     mask = np.zeros((nf, nk), dtype=float)

#     if pass_region == 'above':
#         # Keep high apparent velocity (reflection signal)
#         # Reject low apparent velocity (ground roll, guided waves)
#         if vmin is not None and vmax is not None:
#             mask = ((apparent_vel >= vmin) & (apparent_vel <= vmax)).astype(float)
#         elif vmin is not None:
#             mask = (apparent_vel >= vmin).astype(float)
#         elif vmax is not None:
#             mask = (apparent_vel <= vmax).astype(float)

#     elif pass_region == 'below':
#         # Keep low apparent velocity (isolate ground roll)
#         if vmin is not None:
#             mask = (apparent_vel <= vmin).astype(float)

#     # ── Cosine taper along velocity boundary ──────────────────────────────────
#     if taper_width > 0 and vmin is not None:
#         for ik in range(nk):
#             k_val = abs(wavenum[ik])
#             if k_val < 1e-10:
#                 continue
#             # Velocity boundary at this wavenumber
#             f_boundary = vmin * k_val     # Hz at vmin boundary
#             # Find frequency index of boundary
#             f_idx = np.searchsorted(freqs, f_boundary)
#             lo    = max(0, f_idx - taper_width)
#             hi    = min(nf, f_idx + taper_width)
#             if hi > lo:
#                 taper = np.hanning(hi - lo)
#                 if pass_region == 'above':
#                     # Taper rises from 0 to 1 going up in frequency
#                     mask[lo:hi, ik] = taper
#                 else:
#                     # Taper falls from 1 to 0 going up in frequency
#                     mask[lo:hi, ik] = taper[::-1]
#     return mask
# gather_FK,freqs,wavenum = seis_fft2dv2(gather_cdp.T,nt,nx,dx=dx,
#                                           dt=dt,mode='forward')
# mask = build_fkmask2(gather_FK,freqs,wavenum, vmin=1500, vmax=None,
#                      taper_width=5,pass_region='above')
# D_FK_filtered = gather_FK * mask
# fk_filtered,_,_ = seis_fft2dv2(D_FK_filtered,nt,nx,dx=dx,dt=dt,mode='inverse')