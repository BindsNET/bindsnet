"""``MCC_learning.InhibitorySTDP``: inhibition that brings each target neuron to a rate.

Vogels et al. (2011), *Science* 334:1569, eq. 1, spike by spike as in Agnes et al.
(2020), *J. Neurosci.* 40:9634, eqs. 15 to 17. ``inhibitory_reference.py`` was written
from the two papers alone, before the rule. Its weights are sizes, 0 or more; those of
BindsNET are negative. Each docstring names the deliberate wrong changes that its test
was seen to catch.
"""

import math
import re
from copy import deepcopy
from pathlib import Path

import inhibitory_reference as paper
import numpy as np
import pytest
import torch
from shape_reference import conv, dense, local

from bindsnet.learning import MCC_learning
from bindsnet.learning.MCC_learning import InhibitorySTDP
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import ConductanceNodes, Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local
from bindsnet.network.topology import MCC_Connection, MulticompartmentConnection
from bindsnet.network.topology_features import Weight

TRACES = {"traces": True, "traces_additive": True}


def _connection(
    w,
    source_shape,
    target_shape,
    rate=5.0,
    nu=1e-3,
    batch=1,
    dt=1.0,
    low=-10.0,
    topology=None,
    layers=({}, {}),
    **options,
):
    """A connection between two layers whose spikes the test sets itself."""
    pair = []
    for shape, own in zip((source_shape, target_shape), layers):
        layer = Input(shape=list(shape), **{**TRACES, **own})
        layer.compute_decays(dt)
        layer.set_batch_size(batch)
        pair.append(layer)
    weight = Weight(
        "w",
        w,
        range=[low, 0.0],
        learning_rule=InhibitorySTDP,
        nu=nu,
        target_rate=rate,
        **options,
    )
    connection = MulticompartmentConnection(*pair, "cpu", [weight], topology=topology)
    connection.dt = dt
    return connection


def _step(connection, s_pre, s_post):
    connection.source.forward(s_pre)
    connection.target.forward(s_post)
    connection.update(learning=True)
    w = connection.w
    return (w.to_dense() if w.is_sparse else w).detach().clone()


def _spikes(steps, batch, shape, p=0.2, seed=None):
    g = None if seed is None else torch.Generator().manual_seed(seed)
    return (torch.rand(steps, batch, *shape, generator=g) < p).float()


# --- The formula ----------------------------------------------------------------------


@pytest.mark.parametrize("taus", [(20.0, 20.0), (20.0, 35.0)])
@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("batch", [1, 8])
def test_against_the_papers(batch, dt, taus):
    """Every weight after every step, against the loop. The weights start at both ends
    of the range and in the middle, so both bounds are met.

    Caught: no alpha, that of continuous time, or that of one trace for both; alpha at
    the target spikes; either term with the other sign; the target trace without the
    spikes of this step; the change multiplied by ``dt``.
    """
    eta, low, rate = 0.02, -1.0, 100.0
    w0 = torch.linspace(0.0, 1.0, 12).view(4, 3)
    connection = _connection(
        -w0,
        [4],
        [3],
        rate,
        eta,
        batch,
        dt,
        low,
        layers=[{"tc_trace": tau} for tau in taus],
    )
    s_pre, s_post = _spikes(80, batch, [4], seed=0), _spikes(80, batch, [3], seed=1)
    # With one time constant this is ``alpha_for``; with two each has its own mean.
    alpha = sum(paper.alpha_for(rate, tau, dt) for tau in taus) / 2
    sizes = paper.reference(
        s_pre.numpy(),
        s_post.numpy(),
        w0.double().numpy(),
        eta,
        alpha,
        *taus,
        dt,
        -low,
    )
    for t in range(80):
        w = _step(connection, s_pre[t], s_post[t])
        np.testing.assert_allclose(-w.double(), sizes[t], rtol=0, atol=3e-6)
    assert np.abs(sizes[-1] - w0.numpy()).max() > 0.1
    assert (sizes == 0).any() and (sizes == 1).any()  # both bounds were met


SHAPES = {
    "dense": ([7], [5], Dense, lambda: dense(7, 5)),
    "sparse": ([7], [5], Dense, lambda: dense(7, 5)),
    "local": (
        [2, 6],
        [2, 3],
        lambda: Local(kernel_size=2, stride=2, n_filters=2),
        lambda: local(2, [6], 2, [2], [2]),
    ),
    "conv": (
        [2, 6],
        [3, 5],
        lambda: Conv(2),
        lambda: conv(2, [6], 3, [2], [1], [0], [1]),
    ),
}


@pytest.mark.parametrize("rates", ["one", "one per weight"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_connection_shape(shape, batch, rates):
    """The same formula with the sum over the synapses that share a weight.

    Caught: the same, but for the last.
    """
    source, target, topology, synapses = SHAPES[shape]
    synapses = synapses()
    size = synapses.param_shape
    g = torch.Generator().manual_seed(3)
    stored = (torch.rand(size, generator=g) < 0.5) | (shape != "sparse")
    w = -(0.5 + torch.rand(size, generator=g)) * stored
    nu = torch.tensor(0.01)
    if rates == "one per weight":
        nu = 0.01 * torch.rand(size, generator=g)
    connection = _connection(
        w.clone(),
        source,
        target,
        40.0,
        (nu, nu),
        batch,
        topology=topology(),
        sparse=shape == "sparse",
    )
    alpha = paper.alpha_for(40.0, 20.0, 1.0)
    w, start = w.double(), w
    s_pre = _spikes(30, batch, source, seed=0)
    s_post = _spikes(30, batch, target, 0.1, seed=1)
    for t in range(30):
        got = _step(connection, s_pre[t], s_post[t])
        x_pre, x_post = connection.source.x, connection.target.x
        change = synapses.corr(x_pre, s_post[t])
        change += synapses.corr(s_pre[t], x_post.double() - alpha)
        w = w - nu * change.sum(0) * stored
        torch.testing.assert_close(got.double(), w, rtol=0, atol=1e-5)
    assert w.max() < 0 or shape == "sparse"  # no bound was met
    assert (w - start).abs().max() > 0.01


# --- The rate at which it stops -------------------------------------------------------


@pytest.mark.parametrize("dt", [1.0, 0.1])
def test_the_target_rate_becomes_the_papers_constant(dt):
    """5 Hz is alpha = 0.205042 at a step of 1 ms and close to the paper's 0.2 at 0.1
    ms.

    Caught: the alpha of continuous time.
    """
    rule = _connection(-torch.ones(1, 1), [1], [1], dt=dt).update_rule
    assert float(rule.alpha) == pytest.approx(paper.alpha_for(5.0, 20.0, dt), rel=1e-5)
    assert float(rule.alpha) == pytest.approx(0.205042 if dt == 1 else 0.2005, rel=1e-5)


def test_drift_at_four_target_rates():
    """Independent spikes, the source at 10 Hz: the mean change of a weight in a second
    is that of the closed form. With the paper's alpha of 0.2 it is 0 at 4.8771 Hz.

    Caught: no alpha; either term with the other sign; alpha at the target spikes.
    """
    rate = 0.2 * -math.expm1(-1 / 20) / 2 * 1000  # the rate for which alpha is 0.2
    assert rate == pytest.approx(4.8771, abs=1e-4)
    posts = torch.tensor([2.5, rate, 5.0, 10.0]).repeat_interleave(50)
    n_pre, batch, steps, eta = 400, 10, 6000, 1e-3
    connection = _connection(
        torch.full((n_pre, 200), -1.0), [n_pre], [200], rate, eta, batch
    )
    g = torch.Generator().manual_seed(0)
    for t in range(100 + steps):  # the first 100 steps fill the traces
        s_pre = (torch.rand(batch, n_pre, generator=g) < 10.0 / 1000).float()
        s_post = (torch.rand(batch, 200, generator=g) < posts / 1000).float()
        w = _step(connection, s_pre, s_post)
        if t == 99:
            before = w
    seconds = batch * steps / 1000
    drift = (before - w).double() / (eta * seconds)
    drift = drift.mean(0).view(
        4, 50
    )  # one per target neuron, and these are independent
    mean, error = drift.mean(1), drift.std(1) / math.sqrt(50)
    want = [
        paper.drift_per_second(10.0, float(r), 0.2, 20.0, 1.0)
        for r in posts[::50].double()
    ]
    np.testing.assert_allclose(want, [-0.9748, 0.0, 0.0504, 2.1008], atol=1e-4)
    assert (error < 0.1).all()
    assert ((mean - torch.tensor(want)).abs() < 4 * error + 0.01).all(), (mean, error)


@pytest.mark.parametrize("nodes", [LIFNodes, ConductanceNodes])
@pytest.mark.parametrize("rate", [5.0, 15.0])
def test_a_neuron_settles_at_its_target_rate(rate, nodes):
    """Neurons with fixed excitation, which alone makes them fire far above the target,
    come to within 10% of it. The weights start at 0: no inhibition. They settle up to
    3% above the rate: an inhibitory spike holds back the target spikes that would
    follow it, so there are fewer pairs than of independent spikes. With 100 inhibitory
    neurons in place of 400 each spike weighs more, and it is 5 to 7%.

    Caught: no alpha; the source spikes with the other sign.
    """
    torch.manual_seed(0)
    n, batch = 10, 16
    net = Network(dt=1.0, batch_size=batch)
    net.add_layer(Input(n=100), "E")
    net.add_layer(Input(n=400, **TRACES), "I")
    own = {"theta_plus": 0.0, "one_spike": False} if nodes is ConductanceNodes else {}
    net.add_layer(nodes(n=n, **TRACES, **own), "Y")
    size = {LIFNodes: 1.6, ConductanceNodes: 1.0}[nodes]
    excitation = size * (0.5 + torch.rand(100, n))
    net.add_connection(MCC_Connection(net.layers["E"], net.layers["Y"], w=excitation))
    inhibition = MCC_Connection(
        net.layers["I"],
        net.layers["Y"],
        w=torch.zeros(400, n),
        wmin=-5 * size,
        wmax=0.0,
        nu=5e-4 * size,
        update_rule=InhibitorySTDP,
        target_rate=rate,
    )
    net.add_connection(inhibition)

    monitor = net.add_monitor(Monitor(net.layers["Y"], ["s"], time=500), "Y")

    def fired(seconds):
        spikes = torch.zeros(n)
        for _ in range(int(2 * seconds)):
            x = {k: _spikes(500, batch, [m], 0.02) for k, m in (("E", 100), ("I", 400))}
            net.run(x, time=500)
            spikes += monitor.get("s").float().sum((0, 1))
        return spikes / (batch * seconds)

    free = fired(0.5)
    fired(4)
    settled = fired(4)
    assert free.min() > 2 * rate
    assert ((settled - rate).abs() < 0.1 * rate).all(), settled
    assert inhibition.w.max() <= 0 and inhibition.w.min() > -5 * size


# --- What fits ------------------------------------------------------------------------


def test_what_the_rule_refuses():
    """Whatever would bring the neurons to another rate, or to none.

    Caught: each of these checks left out.
    """

    def build(**options):
        given = {"w": -torch.ones(3, 2), "source_shape": [3], "target_shape": [2]}
        return _connection(**{**given, **options})

    build()
    for side in ((0, 1), (1, 0)):
        for wrong in ({"traces_additive": False}, {"traces": False}):
            layers = [wrong if i else {} for i in side]
            with pytest.raises(ValueError, match="traces_additive=True"):
                build(layers=layers)
        several = {"tc_trace": torch.tensor([10.0, 20.0, 30.0])[: 3 - side[1]]}
        endless = {"tc_trace": math.inf}  # alpha would be infinite, the weights nan
        for wrong in (several, endless):
            with pytest.raises(ValueError, match="one finite tc_trace"):
                build(layers=[wrong if i else {} for i in side])
    for rate in (0.0, -5.0, math.inf, math.nan, "5", None):
        with pytest.raises((ValueError, TypeError), match="target_rate"):
            build(rate=rate)
    with pytest.raises(ValueError, match="one learning rate"):
        build(nu=(1e-3, 1e-2))
    for option in ({"norm": 5.0}, {"decay": 1e-4}):  # another settled rate
        with pytest.raises(ValueError, match="Leave out"):
            build(**option)

    def weight(**options):
        layers = [Input(n=n, **TRACES) for n in (3, 2)]
        rule = {"learning_rule": InhibitorySTDP, "nu": 1e-3, "target_rate": 5.0}
        feature = Weight("w", -torch.ones(3, 2), **{**rule, **options})
        return MulticompartmentConnection(*layers, "cpu", [feature])

    weight(range=[-1.0, 0.0])
    weight(range=[-2.0, -0.5])
    for high in (1.0, math.inf, torch.tensor([[0.0, 0.0], [0.0, 0.1], [0.0, 0.0]])):
        with pytest.raises(ValueError, match="negative weights"):
            weight(range=[-1.0, high])
    with pytest.raises(ValueError, match="negative weights"):
        weight()  # no limits
    connection = weight(range=[-1.0, 0.0])
    connection.dt = 1.0
    connection.wmax = 1.0  # after it was built
    with pytest.raises(ValueError, match="negative weights"):
        connection.update(learning=True)


def test_fixed_signs():
    """With ``enforce_polarity`` a source neuron that counts as excitatory is held at 0
    or above, so this rule could never change it. Neurons whose weights start at 0 count
    as excitatory unless the signs are given.

    Caught: this check left out; a check that all signs are positive.
    """

    def build(w, how):
        return _connection(w, [3], [2], nu=0.1, enforce_polarity=how)

    zeros = torch.zeros(3, 2)
    half = torch.tensor([[-1.0, -1.0], [0.0, 0.0], [-1.0, -1.0]])
    for w in (zeros, half):
        with pytest.raises(ValueError, match="start below 0, or give the signs"):
            build(w, True)
    for c in (build(-torch.ones(3, 2), True), build(zeros, torch.zeros(3, 1).bool())):
        before = c.w.clone()
        after = _step(c, torch.ones(1, 3), torch.ones(1, 2))
        assert (after < before).all()


def test_scaling_the_rates():
    """One factor for both sides. A network asks all its rules before it changes one, so
    a refusal leaves the rates of the others as they were.

    Caught: a pair of two factors taken; the network that scales while it asks.
    """
    rule = _connection(-torch.ones(3, 2), [3], [2]).update_rule
    for factor in (0.5, (0.5, 0.5)):
        rule.scale_learning_rates(factor)
    assert rule.nu.tolist() == pytest.approx([2.5e-4, 2.5e-4])
    with pytest.raises(ValueError, match="one number, or a pair"):
        rule.scale_learning_rates((1.0, 1.0, 1.0))

    net, target = Network(), LIFNodes(n=2, **TRACES)
    net.add_layer(target, "Y")
    for name, w, high, options in (
        ("X", 1.0, 2.0, {"update_rule": MCC_learning.PostPre}),
        ("I", -1.0, 0.0, {"update_rule": InhibitorySTDP, "target_rate": 5.0}),
    ):
        source = Input(n=3, **TRACES)
        net.add_layer(source, name)
        w = w * torch.ones(3, 2)
        net.add_connection(
            MCC_Connection(source, target, w=w, wmin=-2.0, wmax=high, nu=0.1, **options)
        )
    rules = [c.update_rule for c in net.connections.values()]
    with pytest.raises(ValueError, match="one learning rate"):
        net.scale_learning_rates((0.5, 1.0))
    assert [r.nu.tolist() for r in rules] == [pytest.approx([0.1, 0.1])] * 2
    net.scale_learning_rates(0.5)
    assert [r.nu.tolist() for r in rules] == [pytest.approx([0.05, 0.05])] * 2


def test_what_is_changed_later_counts():
    """Another time constant, another step or another target rate, set after the rule
    was built, gives another alpha at the next step.

    Caught: alpha worked out once; the first target rate kept; the layers looked at only
    when the rule is built.
    """
    connection = _connection(-torch.ones(2, 2), [2], [2])
    rule = connection.update_rule
    quiet = torch.zeros(1, 2)

    def alpha():
        _step(connection, quiet, quiet)
        return float(rule.alpha)

    assert alpha() == pytest.approx(paper.alpha_for(5.0, 20.0, 1.0), rel=1e-5)
    for layer in (connection.source, connection.target):
        layer.tc_trace.fill_(40.0)
        layer.compute_decays(1.0)
    assert alpha() == pytest.approx(paper.alpha_for(5.0, 40.0, 1.0), rel=1e-5)
    connection.dt = 0.5
    for layer in (connection.source, connection.target):
        layer.compute_decays(0.5)
    assert alpha() == pytest.approx(paper.alpha_for(5.0, 40.0, 0.5), rel=1e-5)
    rule.target_rate = 8.0
    assert alpha() == pytest.approx(paper.alpha_for(8.0, 40.0, 0.5), rel=1e-5)

    # What the constructor refuses is refused later too.
    connection.source.traces_additive = False
    with pytest.raises(ValueError, match="traces_additive=True"):
        alpha()
    connection.source.traces_additive = True
    connection.target.tc_trace = torch.tensor([20.0, 40.0])
    connection.target.compute_decays(0.5)
    with pytest.raises(ValueError, match="one finite tc_trace"):
        alpha()


@pytest.mark.parametrize("changes", range(1, 5))
def test_a_copy_counts_for_itself(changes):
    """A copied tensor counts its changes from 0 again, so the count of the original
    says nothing about it.

    Caught: the alpha of the original kept in the copy.
    """
    connection = _connection(-torch.ones(2, 2), [2], [2])
    for layer in (connection.source, connection.target):
        for _ in range(2):  # changes that the copy does not know of
            layer.trace_decay.mul_(1.0)
            layer.trace_scale.mul_(1.0)
    quiet = torch.zeros(1, 2)
    _step(connection, quiet, quiet)
    copy = deepcopy(connection)
    for layer in (copy.source, copy.target):
        for _ in range(changes):
            layer.trace_decay.fill_(math.exp(-1 / 40.0))
            layer.trace_scale.fill_(1.0)
    _step(copy, quiet, quiet)
    assert float(copy.update_rule.alpha) == pytest.approx(
        paper.alpha_for(5.0, 40.0, 1.0), rel=1e-5
    )


def test_traces_of_another_size():
    """``trace_scale`` multiplies the traces, and with them the constant: the target
    rate stays what it was.

    Caught: an alpha that leaves out ``trace_scale``.
    """
    layers = [{"trace_scale": 3.0}, {"trace_scale": 3.0}]
    large = _connection(-torch.ones(2, 2), [2], [2], nu=1e-3, layers=layers)
    plain = _connection(-torch.ones(2, 2), [2], [2], nu=3e-3)
    s_pre, s_post = (_spikes(50, 1, [2], seed=i) for i in range(2))
    for t in range(50):
        a, b = (_step(c, s_pre[t], s_post[t]) for c in (large, plain))
    torch.testing.assert_close(a, b)
    assert (a + 1).abs().max() > 0.01


def test_goes_on_from_a_state_dict():
    """The rule itself remembers nothing: the traces are those of the layers."""

    def build():
        net = Network()
        source, target = Input(n=5, **TRACES), LIFNodes(n=4, thresh=-60.0, **TRACES)
        net.add_layer(source, "X")
        net.add_layer(target, "Y")
        net.add_connection(MCC_Connection(source, target, w=3 * torch.ones(5, 4)))
        second = Input(n=5, **TRACES)
        net.add_layer(second, "I")
        rule = {"update_rule": InhibitorySTDP, "target_rate": 20.0, "nu": 0.05}
        net.add_connection(
            MCC_Connection(
                second, target, w=-torch.ones(5, 4), wmin=-9.0, wmax=0.0, **rule
            )
        )
        return net

    x = {k: _spikes(60, 1, [5], seed=i) for i, k in enumerate("XI")}
    whole, first, rest = build(), build(), build()
    whole.run({k: v.clone() for k, v in x.items()}, time=60)
    first.run({k: v[:30].clone() for k, v in x.items()}, time=30)
    rest.load_state_dict(first.state_dict())
    rest.run({k: v[30:].clone() for k, v in x.items()}, time=30)
    weights = [net.connections[("I", "Y")].w for net in (whole, rest)]
    assert torch.equal(*weights)
    assert not torch.equal(weights[0], -torch.ones(5, 4))


def test_the_example_of_the_readme():
    """It builds as it is printed, and the rule can make a step."""
    text = Path(MCC_learning.__file__).with_name("README.md").read_text()
    text = text.split("## Inhibition that matches excitation")[1]
    names = {}
    exec(re.search(r"```python\n(.*?)```", text, re.S).group(1), names)
    net, connection = Network(), names["connection"]
    net.add_layer(names["inhibitory"], "I")
    net.add_layer(names["target"], "Y")
    net.add_connection(connection)
    x = {"I": torch.ones(3, 1, 400), "Y": 100.0 * torch.ones(3, 1, 10)}
    net.run(x, time=3)
    assert connection.w.min() < 0
    assert float(connection.update_rule.alpha) == pytest.approx(0.205042, rel=1e-5)
