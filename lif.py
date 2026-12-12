"""Leaky integrate-and-fire (LIF) neuron and small E/I network.

Pure NumPy implementation, written to be read and explained: every
parameter is explicit, units are stated, and the integration is a
simple forward-Euler step so the dynamics are transparent.

Model (current-based LIF):
    tau_m * dV/dt = -(V - V_rest) + R * I(t)
    if V >= V_th: spike, V <- V_reset, refractory period t_ref
"""
import numpy as np

# Default single-neuron parameters (typical cortical values)
PARAMS = dict(
    tau_m=20.0,    # membrane time constant (ms)
    v_rest=-65.0,  # resting potential (mV)
    v_th=-50.0,    # spike threshold (mV)
    v_reset=-65.0,  # reset potential (mV)
    r_m=10.0,      # membrane resistance (MOhm); I in nA -> R*I in mV
    t_ref=2.0,     # absolute refractory period (ms)
)


def simulate_lif(current, dt=0.1, params=None):
    """Simulate one LIF neuron driven by an input current trace.

    Parameters
    ----------
    current : array_like
        Input current in nA, one value per time step.
    dt : float
        Time step in ms.

    Returns
    -------
    v : ndarray
        Membrane potential trace in mV.
    spike_times : ndarray
        Spike times in ms.
    """
    p = {**PARAMS, **(params or {})}
    current = np.asarray(current, dtype=float)
    v = np.empty(len(current))
    v[0] = p["v_rest"]
    spikes = []
    refractory_until = -1.0
    for i in range(1, len(current)):
        t = i * dt
        if t < refractory_until:
            v[i] = p["v_reset"]
            continue
        dv = (-(v[i - 1] - p["v_rest"]) + p["r_m"] * current[i - 1]) / p["tau_m"]
        v[i] = v[i - 1] + dv * dt
        if v[i] >= p["v_th"]:
            spikes.append(t)
            v[i] = p["v_reset"]
            refractory_until = t + p["t_ref"]
    return v, np.array(spikes)


def fi_curve(currents, duration_ms=1000.0, dt=0.1, params=None):
    """Steady firing rate (Hz) for constant input currents (nA)."""
    rates = []
    steps = int(duration_ms / dt)
    for current in currents:
        _, spikes = simulate_lif(np.full(steps, current), dt=dt, params=params)
        rates.append(len(spikes) / (duration_ms / 1000.0))
    return np.array(rates)


def simulate_ei_network(n_exc=80, n_inh=20, duration_ms=1000.0, dt=0.1,
                        seed=42, ext_rate_hz=800.0):
    """Random recurrent network of LIF neurons (80% E / 20% I default).

    Synapses are current-based exponentials delivered as instantaneous
    current kicks decaying with tau_syn. External drive is Poisson.
    Connectivity is random with p=0.1; excitatory weights are weaker
    than inhibitory ones, the standard balanced-network recipe.

    Returns dict with spike times/neuron ids, per-population mean
    firing rates (Hz) and the parameters used.
    """
    rng = np.random.default_rng(seed)
    n = n_exc + n_inh
    steps = int(duration_ms / dt)
    tau_syn = 5.0      # synaptic decay (ms)
    w_exc, w_inh = 0.06, 0.24   # nA kicks; inhibition 4x stronger
    p_conn = 0.1

    weights = (rng.random((n, n)) < p_conn) * np.where(
        np.arange(n)[None, :] < n_exc, w_exc, -w_inh)
    np.fill_diagonal(weights, 0.0)

    v = np.full(n, PARAMS["v_rest"])
    syn_current = np.zeros(n)
    refractory = np.zeros(n)
    spike_times, spike_ids = [], []
    ext_prob = ext_rate_hz * dt / 1000.0
    w_ext = 0.35  # external Poisson kick (nA)

    for step in range(steps):
        t = step * dt
        ext = (rng.random(n) < ext_prob) * w_ext
        syn_current += ext
        active = t >= refractory
        dv = (-(v - PARAMS["v_rest"]) + PARAMS["r_m"] * syn_current) / PARAMS["tau_m"]
        v = np.where(active, v + dv * dt, PARAMS["v_reset"])
        fired = active & (v >= PARAMS["v_th"])
        if fired.any():
            ids = np.flatnonzero(fired)
            spike_times.extend([t] * len(ids))
            spike_ids.extend(ids.tolist())
            syn_current += weights[:, ids].sum(axis=1)
            v[fired] = PARAMS["v_reset"]
            refractory[fired] = t + PARAMS["t_ref"]
        syn_current *= np.exp(-dt / tau_syn)

    spike_times = np.array(spike_times)
    spike_ids = np.array(spike_ids)
    seconds = duration_ms / 1000.0
    return {
        "spike_times_ms": spike_times,
        "spike_ids": spike_ids,
        "n_exc": n_exc,
        "n_inh": n_inh,
        "rate_exc_hz": float((spike_ids < n_exc).sum() / n_exc / seconds) if len(spike_ids) else 0.0,
        "rate_inh_hz": float((spike_ids >= n_exc).sum() / n_inh / seconds) if len(spike_ids) else 0.0,
    }
