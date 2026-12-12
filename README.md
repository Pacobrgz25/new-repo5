# LIF Neuron and E/I Network Simulation

A small, readable NumPy simulation of a leaky integrate-and-fire (LIF)
neuron and a recurrent excitatory/inhibitory network, built to learn
the basics of computational neuroscience by implementing them from
scratch — no simulator framework, every parameter explicit.

![Simulation result](simulation_result.svg)

## Model

Current-based LIF neuron, forward-Euler integration (dt = 0.1 ms):

```
tau_m * dV/dt = -(V - V_rest) + R * I(t)
if V >= V_th: spike, V <- V_reset, 2 ms refractory period
```

Default parameters: tau_m = 20 ms, V_rest = V_reset = -65 mV,
V_th = -50 mV, R = 10 MOhm. Rheobase is therefore 1.5 nA, which the
f-I curve below confirms: no spikes at or below 1.5 nA.

## Results (seed 42, reproducible with `python make_figure.py`)

- **Single neuron**, step current 0 → 2 → 3 nA over 500 ms: 19 spikes,
  first spike at 127.7 ms.
- **f-I curve** (1 s constant current): 0 Hz up to 1.5 nA, then
  33 Hz at 2 nA, 63 Hz at 3 nA, 88 Hz at 4 nA.
- **E/I network** (80 excitatory + 20 inhibitory neurons, random
  connectivity p = 0.1, inhibitory weights 4x excitatory, Poisson
  external drive, 1 s): mean rates 10.2 Hz (E) and 10.9 Hz (I),
  1038 spikes total — an asynchronous, balanced regime rather than
  synchronous bursting.

## Run it

```bash
pip install -r requirements.txt
python make_figure.py     # prints results, saves simulation_result.svg
pip install -r requirements-dev.txt
pytest -q                 # 5 unit tests
```

## What's tested

Resting state with no input, subthreshold current producing no spikes,
refractory period respected between spikes, monotonic f-I curve, and
deterministic network output for a fixed seed.

## Limitations

- Point neurons only: no morphology, no conductance-based synapses,
  no short-term plasticity, no adaptation.
- Forward Euler at dt = 0.1 ms; fine for these time constants, not a
  substitute for event-driven or exponential-Euler integration.
- Learning exercise, not a research model; parameters are textbook
  values, not fitted to data.

## Skills

Python · NumPy · computational neuroscience · LIF model ·
balanced E/I networks · reproducible figures · unit testing · CI
