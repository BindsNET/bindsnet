"""
How strongly a synapse answers in the long run to regular spikes at a given rate: one that
tires, and one that strengthens first. Repeats the steady responses of Tsodyks, Pawelzik &
Markram (1998), Neural Computation 10:821, for the two parameter sets of their Fig. 1.
Beside each response of the network stands the value that their eqs. (2.1) to (2.3) give.

    python examples/short_term/response_against_rate.py [--plot figure.png]
"""

import argparse
import math

import torch

from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection
from bindsnet.network.topology_features import ShortTermPlasticity, Weight

GAPS = [1000, 500, 200, 100, 65, 45, 30, 20, 15, 10]  # ms between two spikes
TIME = 5000  # ms
SYNAPSES = {  # A in pA, the response to a spike that uses all resources; times in ms
    "tiring": dict(A=250.0, U=0.5, tc_rec=800.0, tc_facil=0.0),
    "strengthening": dict(A=1540.0, U=0.03, tc_rec=130.0, tc_facil=530.0),
}


def simulate(A, **parameters):
    """The last response at each rate; one sample of the batch for each."""
    network = Network(batch_size=len(GAPS))
    network.add_layer(Input(n=1), "in")
    network.add_layer(LIFNodes(n=1), "out")
    features = [ShortTermPlasticity("stp", **parameters), Weight("A", torch.tensor(A))]
    connection = MulticompartmentConnection(
        network.layers["in"], network.layers["out"], "cpu", features, traces=True
    )
    network.add_connection(connection, "in", "out")
    network.add_monitor(Monitor(connection, ["activity"]), "current")
    steps = torch.arange(TIME)
    spikes = torch.stack([steps % gap == 0 for gap in GAPS], 1).unsqueeze(-1)
    network.run({"in": spikes}, time=TIME)
    current = network.monitors["current"].get("activity")[..., 0]
    return [sample[sample > 0][-1].item() for sample in current.unbind(1)]


def equations(gap, A, U, tc_rec, tc_facil):
    """The fixed point of eqs. (2.1) to (2.3) for one spike every ``gap`` ms."""
    recovered = 1 - math.exp(-gap / tc_rec)
    u = U / (1 - (1 - U) * math.exp(-gap / tc_facil)) if tc_facil else U
    return A * u * recovered / (1 - (1 - u) * (1 - recovered))


parser = argparse.ArgumentParser()
parser.add_argument("--plot", help="also draw the curves into this file")
args = parser.parse_args()

results = {name: simulate(**values) for name, values in SYNAPSES.items()}
print("steady response in pA (the equations)")
print("rate in Hz" + "".join(f"{name:>24s}" for name in SYNAPSES))
for i, gap in enumerate(GAPS):
    cells = (
        f"{results[name][i]:12.2f} ({equations(gap, **values):8.2f})"
        for name, values in SYNAPSES.items()
    )
    print(f"{1000 / gap:10.1f}" + " ".join(f"{cell:>23s}" for cell in cells))

if args.plot:
    import matplotlib.pyplot as plt

    for name, responses in results.items():
        plt.plot([1000 / gap for gap in GAPS], responses, "o-", label=name)
    plt.xlabel("Spikes per second")
    plt.ylabel("Steady response (pA)")
    plt.legend()
    plt.savefig(args.plot)
