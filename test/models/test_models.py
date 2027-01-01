import numpy as np
import pytest
import torch
import torch.nn as nn

from bindsnet import models
from bindsnet.conversion import Permute, ann_to_snn
from bindsnet.learning import MCC_learning, PostPre, learning
from bindsnet.models import DiehlAndCook2015, TwoLayerNetwork
from bindsnet.network import Network, topology
from bindsnet.network.nodes import DiehlAndCookNodes, Input, LIFNodes
from bindsnet.network.topology import (
    Connection,
    LocalConnection,
    MulticompartmentConnection,
)


class TestTwoLayerNetwork:
    def test_init(self):
        for n_inpt in [50, 100, 200]:
            for n_neurons in [50, 100, 200]:
                for dt in [1.0, 2.0]:
                    network = TwoLayerNetwork(n_inpt, n_neurons=n_neurons, dt=dt)

                    assert network.n_inpt == n_inpt
                    assert network.n_neurons == n_neurons
                    assert network.dt == dt

                    assert (
                        isinstance(network.layers["X"], Input)
                        and network.layers["X"].n == n_inpt
                    )
                    assert (
                        isinstance(network.layers["Y"], LIFNodes)
                        and network.layers["Y"].n == n_neurons
                    )
                    assert isinstance(
                        network.connections[("X", "Y")], MulticompartmentConnection
                    )
                    assert (
                        network.connections[("X", "Y")].source.n == n_inpt
                        and network.connections[("X", "Y")].target.n == n_neurons
                    )


class TestDiehlAndCook2015:
    def test_init(self):
        for n_inpt in [50, 100, 200]:
            for n_neurons in [50, 100, 200]:
                for dt in [1.0, 2.0]:
                    for exc in [13.3, 14.53]:
                        for inh in [10.5, 12.2]:
                            network = DiehlAndCook2015(
                                n_inpt=n_inpt,
                                n_neurons=n_neurons,
                                exc=exc,
                                inh=inh,
                                dt=dt,
                            )

                            assert network.n_inpt == n_inpt
                            assert network.n_neurons == n_neurons
                            assert network.dt == dt
                            assert network.exc == exc
                            assert network.inh == inh

                            assert (
                                isinstance(network.layers["X"], Input)
                                and network.layers["X"].n == n_inpt
                            )
                            assert (
                                isinstance(network.layers["Ae"], DiehlAndCookNodes)
                                and network.layers["Ae"].n == n_neurons
                            )
                            assert (
                                isinstance(network.layers["Ai"], LIFNodes)
                                and network.layers["Ae"].n == n_neurons
                            )

                            for conn in [("X", "Ae"), ("Ae", "Ai"), ("Ai", "Ae")]:
                                assert conn in network.connections


# --------------------------------------------------------------------------- #
# The models as they were built from the older classes, up to 0.3.5           #
# --------------------------------------------------------------------------- #

N_IN, N, STEPS = 64, 16, 60
NU, NORM = (1e-2, 1e-2), 6.4


def _old(out, input_connection, recurrent=None):
    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN, traces=True, tc_trace=20.0), name="X")
    net.add_layer(out, name="Y")
    net.add_connection(input_connection(net.layers["X"], out), source="X", target="Y")
    if recurrent is not None:
        net.add_connection(recurrent(out), source="Y", target="Y")
    return net


def _lif(n):
    return LIFNodes(
        n=n,
        traces=True,
        rest=-65.0,
        reset=-65.0,
        thresh=-52.0,
        refrac=5,
        tc_decay=100.0,
    )


def _diehl(n):
    return DiehlAndCookNodes(
        n=n,
        traces=True,
        rest=-65.0,
        reset=-60.0,
        thresh=-52.0,
        refrac=5,
        tc_decay=100.0,
        theta_plus=0.05,
        tc_theta_decay=1e7,
    )


def _dense(source, target):
    w = 0.3 * torch.rand(source.n, target.n)
    return Connection(
        source, target, w=w, update_rule=PostPre, nu=NU, wmin=0.0, wmax=1.0, norm=NORM
    )


def _inhibition(n, inh):
    return -inh * (torch.ones(n, n) - torch.eye(n))


def _old_two():
    return _old(_lif(N), _dense)


def _old_v2():
    def recurrent(y):
        return Connection(y, y, w=_inhibition(N, 17.5), wmin=-17.5, wmax=0)

    return _old(_diehl(N), _dense, recurrent)


def _old_increasing():
    def recurrent(y):
        place = torch.stack((torch.arange(N) // 4, torch.arange(N) % 4), 1).double()
        w = torch.cdist(place, place).sqrt().float()
        return Connection(y, y, w=w / w.max() * 100.0 + 1.0)

    return _old(_diehl(N), _dense, recurrent)


def _old_local():
    n = 4 * 3 * 3  # filters times locations

    def local(x, y):
        return LocalConnection(
            x,
            y,
            kernel_size=4,
            stride=2,
            n_filters=4,
            nu=NU,
            update_rule=PostPre,
            wmin=0.0,
            wmax=1.0,
            norm=0.4,
            input_shape=[8, 8],
        )

    def recurrent(y):
        same_place = torch.kron(1.0 - torch.eye(4), torch.eye(9))
        return Connection(y, y, w=-25.0 * same_place)

    return _old(_diehl(n), local, recurrent)


MODELS = {
    "TwoLayerNetwork": (
        _old_two,
        dict(n_inpt=N_IN, n_neurons=N, nu=NU, norm=NORM),
    ),
    "DiehlAndCook2015v2": (
        _old_v2,
        dict(n_inpt=N_IN, n_neurons=N, nu=NU, norm=NORM),
    ),
    "IncreasingInhibitionNetwork": (
        _old_increasing,
        dict(
            n_input=N_IN,
            n_neurons=N,
            start_inhib=1.0,
            max_inhib=100.0,
            nu=NU,
            norm=NORM,
        ),
    ),
    "LocallyConnectedNetwork": (
        _old_local,
        dict(
            n_inpt=N_IN,
            input_shape=[8, 8],
            kernel_size=4,
            stride=2,
            n_filters=4,
            nu=NU,
            norm=0.4,
            tc_theta_decay=1e7,
            tc_decay=100.0,
            reset=-60.0,
            one_spike_per_field=False,
        ),
    ),
}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _seeded(build, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build().to(device)


def _samples(net, seeds, device):
    # Spikes, voltages, traces and weights after each sample, learning on.
    seen = []
    for seed in seeds:
        net.reset_state_variables()
        torch.manual_seed(seed)  # DiehlAndCookNodes draw which neuron may spike
        draw = torch.rand(STEPS, 1, N_IN, generator=torch.Generator().manual_seed(seed))
        net.run(inputs={"X": (draw < 0.3).byte().to(device)}, time=STEPS)
        y = net.layers["Y"]
        seen += [y.s.clone(), y.v.clone(), y.x.clone(), net.layers["X"].x.clone()]
        seen += [c.w.clone() for c in net.connections.values()]
    return seen


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(MODELS))
def test_a_model_gives_the_numbers_of_the_older_classes(name, device):
    """
    Bit for bit with one sample per batch, several samples one after the other.

    Caught: ``nu`` or ``norm`` not passed to the input connection; the limits of the
    recurrent connection of ``DiehlAndCook2015v2`` left out.
    """
    build, options = MODELS[name]
    old = _seeded(build, 1, device)
    new = _seeded(lambda: getattr(models, name)(**options), 1, device)
    for c in new.connections.values():
        assert isinstance(c, MulticompartmentConnection)
    first = [c.w.clone() for c in new.connections.values()]
    for c, d in zip(old.connections.values(), new.connections.values()):
        assert torch.equal(c.w, d.w)
        assert torch.equal(c.wmin, torch.as_tensor(d.wmin, device=device))
        assert torch.equal(c.wmax, torch.as_tensor(d.wmax, device=device))
    a, b = _samples(old, range(5), device), _samples(new, range(5), device)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert not torch.equal(first[0], new.connections[("X", "Y")].w)  # it learned


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(MODELS))
def test_a_state_dict_of_the_older_classes_loads(name, device):
    """
    The same weights and thresholds, and the same run afterwards.

    Caught: ``_rename_old_keys`` returning at once.
    """
    build, options = MODELS[name]
    old = _seeded(build, 1, device)
    _samples(old, range(3), device)
    state = {k: v.clone() for k, v in old.state_dict().items()}
    new = _seeded(lambda: getattr(models, name)(**options), 2, device)
    new.load_state_dict(state)
    for key, c in old.connections.items():
        assert torch.equal(c.w, new.connections[key].w)
    a, b = _samples(old, range(3, 5), device), _samples(new, range(3, 5), device)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_increasing_inhibition_inhibits_as_in_the_paper():
    """
    Hazan et al. (2018), Sect. II.B and Fig. 3: neurons inhibit each other in proportion
    to the square root of their distance on the lattice, up to 17.5, and not themselves.

    Caught: the defaults before 0.4.0 (``start_inhib=1, max_inhib=100``), which excite;
    the distance without the square root; ``start_inhib=-0.5``.
    """
    side = 5
    net = models.IncreasingInhibitionNetwork(n_input=4, n_neurons=side**2)
    w = net.connections[("Y", "Y")].w
    farthest = ((side - 1) ** 2 * 2) ** 0.5
    for i in range(side**2):
        for j in range(side**2):
            rows, columns = i // side - j // side, i % side - j % side
            distance = (rows**2 + columns**2) ** 0.5
            expected = -17.5 * (distance / farthest) ** 0.5
            assert w[i, j].item() == pytest.approx(expected, abs=1e-5)

    # One spike of the first neuron: the others go down, a far one more than a near one.
    y = net.layers["Y"]
    clamp = torch.zeros(3, side**2, dtype=torch.bool)
    clamp[0, 0] = True
    net.run(inputs={"X": torch.zeros(3, 1, 4)}, time=3, clamp={"Y": clamp})
    v = y.v.view(-1)
    assert (v[1:] < y.rest).all()
    assert v[side**2 - 1] < v[1]
    assert not y.s.any()


def test_locally_connected_network_follows_its_paper():
    """
    Saunders et al. (2019), Sect. 3: eqs. (1) to (3) with the constants of Sect. 3.1, and
    one winner per receptive field. The reference below is written from the paper alone; it
    takes over which of the candidates wins.

    Caught: a reset to -60 mV; time constants of 100 ms and 1e7 ms; one winner for the whole
    layer; the fields of ``one_spike_groups`` taken as the filters.
    """
    side, k, stride, filters, places, steps = 8, 4, 2, 4, 3, 150
    torch.manual_seed(3)
    net = models.LocallyConnectedNetwork(
        n_inpt=side**2,
        input_shape=[side, side],
        kernel_size=k,
        stride=stride,
        n_filters=filters,
        norm=0.4,
    )
    x, y, c = net.layers["X"], net.layers["Y"], net.connections[("X", "Y")]

    # Synapses: neuron (filter, row, column) sees one window of the input.
    fields = places**2
    sees = torch.zeros(side**2, filters * fields, dtype=torch.bool)
    for f in range(filters):
        for r in range(places):
            for q in range(places):
                window = torch.zeros(side, side, dtype=torch.bool)
                window[r * stride : r * stride + k, q * stride : q * stride + k] = True
                sees[:, f * fields + r * places + q] = window.view(-1)

    assert not c.w[~sees].any()
    w = c.w.double()
    v = torch.full((filters * fields,), -65.0, dtype=torch.float64)
    theta, rest = torch.zeros_like(v), torch.zeros_like(v)
    x_pre = torch.zeros(side**2, dtype=torch.float64)
    x_post, pre, post = (
        torch.zeros_like(v),
        torch.zeros_like(x_pre),
        torch.zeros_like(v),
    )
    decay = lambda tau: torch.exp(torch.tensor(-1.0 / tau, dtype=torch.float64))
    field = torch.arange(filters * fields) % fields
    several = total = 0

    spikes = torch.rand(steps, 1, side**2) < 0.25
    for step in range(steps):
        net.run({"X": spikes[step : step + 1]}, time=1)
        inhibition = torch.stack(
            [post[(field == field[i])].sum() - post[i] for i in range(len(post))]
        )
        current = pre @ w - 25.0 * inhibition
        v = -65.0 + (v + 65.0) * decay(20.0) + current * (rest <= 0)
        theta = theta * decay(1e6)
        rest = rest - 1.0
        over = v >= -52.0 + theta
        won = y.s.view(-1).clone()
        assert not (won & ~over).any()
        for place in range(fields):
            assert int(won[field == place].sum()) == int(over[field == place].any())
        v[over], rest[over] = -65.0, 5.0
        theta[over] += 0.05  # losers too: ``charge_losers``
        several += int(won.sum() > 1)
        total += int(won.sum())

        pre, post = spikes[step, 0].double(), won.double()
        x_pre = torch.where(pre > 0, 1.0, x_pre * decay(20.0))
        x_post = torch.where(post > 0, 1.0, x_post * decay(20.0))
        w = w + 1e-2 * torch.outer(x_pre, post) - 1e-4 * torch.outer(pre, x_post)
        w = w.clamp(0.0, 1.0) * sees
        w = w * (0.4 * k * k / w.sum(0))  # each ``run`` ends with the normalization
        assert torch.allclose(y.v.view(-1).double(), v, atol=2e-4)
        assert torch.allclose(y.theta.double(), theta, atol=1e-5)
        assert torch.allclose(c.w.double(), w, atol=2e-6)
    assert total > 50 and several > 5


@pytest.mark.parametrize("name", ["IncreasingInhibitionNetwork", "DiehlAndCook2015v2"])
def test_the_learning_rule_of_a_model_can_be_chosen(name):
    """
    Without a choice ``PostPre``; ``DiehlAndCook`` also gets the paper's accumulating
    traces, as in ``DiehlAndCook2015``.

    Caught: ``learning_rule`` ignored; its options not passed on; the traces left as they are.
    """
    size = {"n_input" if name.startswith("Inc") else "n_inpt": N_IN, "n_neurons": N}

    def rule_and_net(**options):
        net = getattr(models, name)(**size, **options)
        return net.connections[("X", "Y")].pipeline[0].learning_rule, net

    rule, net = rule_and_net()
    assert type(rule) is MCC_learning.PostPre and not net.layers["X"].traces_additive

    rule, net = rule_and_net(learning_rule=MCC_learning.WeightDependentPostPre)
    assert type(rule) is MCC_learning.WeightDependentPostPre
    assert not net.layers["X"].traces_additive
    c = net.connections[("X", "Y")]
    c.norm = None
    before = c.w.clone()
    # Hazan et al. (2019), eq. (3): eta_post x_pre (w_max - w) at a post-synaptic spike.
    net.layers["X"].x.fill_(0.5)
    net.layers["Y"].s[0, 2] = True
    rule.update()
    change = torch.zeros_like(before)
    change[:, 2] = 1e-2 * 0.5 * (1.0 - before[:, 2])
    assert torch.allclose(c.w - before, change, atol=1e-7)

    options = dict(learning_rule_kwargs={"x_tar": 0.3, "mu": 0.7})
    rule, net = rule_and_net(learning_rule=MCC_learning.DiehlAndCook, **options)
    assert (rule.x_tar, rule.mu) == (0.3, 0.7) and net.layers["X"].traces_additive


OLD_CLASSES = [
    getattr(topology, name)
    for name in (
        "Connection SparseConnection MeanFieldConnection Conv1dConnection "
        "Conv2dConnection Conv3dConnection MaxPool1dConnection MaxPool2dConnection "
        "MaxPoo3dConnection LocalConnection LocalConnection1D LocalConnection2D "
        "LocalConnection3D"
    ).split()
] + [learning.LearningRule]


def test_models_and_conversion_build_no_old_class(monkeypatch):
    """
    Neither an old connection class nor an old learning rule.

    Caught: one recurrent connection left as ``Connection``; a weightless connection of
    ``ann_to_snn`` built on ``AbstractConnection``, which makes an old ``NoOp``.
    """

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"{type(self).__name__} is an old class")

    for cls in OLD_CLASSES:
        monkeypatch.setattr(cls, "__init__", refuse)

    nets = [getattr(models, name)(**MODELS[name][1]) for name in MODELS]
    nets.append(models.DiehlAndCook2015(n_inpt=N_IN, n_neurons=N))
    for net in nets:
        net.run(inputs={"X": torch.ones(3, 1, N_IN)}, time=3)

    ann = nn.Sequential(
        nn.ConstantPad2d((1, 0, 0, 1), 0),
        nn.Conv2d(1, 2, 3),
        nn.MaxPool2d(2),
        Permute((0, 2, 3, 1)),
        nn.Linear(18, 3),
    )
    snn = ann_to_snn(ann, input_shape=(1, 7, 7), data=torch.rand(4, 1, 7, 7))
    assert len(snn.connections) == 5
    snn.run(inputs={"Input": torch.ones(8, 1, 1, 7, 7)}, time=8)
