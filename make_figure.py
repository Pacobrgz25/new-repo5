"""Reproducible figure: single LIF neuron, f-I curve, E/I raster."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lif import fi_curve, simulate_ei_network, simulate_lif

DT = 0.1
duration = 500.0
t = np.arange(0, duration, DT)
# Step current: silent, then two drive levels
current = np.zeros_like(t)
current[(t >= 100) & (t < 300)] = 2.0
current[t >= 300] = 3.0
v, spikes = simulate_lif(current, dt=DT)
print(f"Single neuron: {len(spikes)} spikes, first at {spikes[0]:.1f} ms")

currents = np.linspace(0, 4, 17)
rates = fi_curve(currents)
print("f-I rates (Hz):", dict(zip(currents.round(2), rates.round(1))))

net = simulate_ei_network()
print(f"E/I network: E rate {net['rate_exc_hz']:.1f} Hz, "
      f"I rate {net['rate_inh_hz']:.1f} Hz, "
      f"{len(net['spike_times_ms'])} spikes total")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(t, v, lw=0.8)
axes[0].axhline(-50, color="r", ls="--", lw=0.8, label="Threshold")
axes[0].set_xlabel("Time (ms)")
axes[0].set_ylabel("Membrane potential (mV)")
axes[0].set_title("LIF neuron, step current 0/2/3 nA")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(currents, rates, "o-")
axes[1].set_xlabel("Input current (nA)")
axes[1].set_ylabel("Firing rate (Hz)")
axes[1].set_title("f-I curve (1 s constant current)")
axes[1].grid(alpha=0.3)

exc = net["spike_ids"] < net["n_exc"]
axes[2].plot(net["spike_times_ms"][exc], net["spike_ids"][exc], ".", ms=2, label="Excitatory")
axes[2].plot(net["spike_times_ms"][~exc], net["spike_ids"][~exc], ".", ms=2, label="Inhibitory")
axes[2].set_xlabel("Time (ms)")
axes[2].set_ylabel("Neuron index")
axes[2].set_title("E/I network raster (80 E + 20 I)")
axes[2].legend(markerscale=4)
axes[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("simulation_result.svg")
print("Saved simulation_result.svg")
