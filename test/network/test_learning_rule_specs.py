# language=rst
"""
Validation of the weight-modifying learning rules against the equations of the
papers they implement. Each reference below is a from-scratch transcription of
the cited equations, driven with the spike trains actually produced by the
network, so the tests check the rule (not the neuron model) step by step.

Sources
-------
* Pair-based trace STDP (``PostPre``, ``WeightDependentPostPre``, ``Hebbian``):
  Morrison, Diesmann & Gerstner (2008), *Biol. Cybern.* 98:459-478,
  Sect. 4.1, eqs. (11)-(15):

  .. math::

     \\dot x_j = -x_j/\\tau_x + \\sum_f \\delta(t - t_j^f) \\qquad (11)

     \\dot y_i = -y_i/\\tau_y + \\sum_f \\delta(t - t_i^f) \\qquad (12)

     \\Delta w_{ij}^+(t_i^f) = F_+(w_{ij})\\, x_j(t_i^f) \\qquad (13)

     \\Delta w_{ij}^-(t_j^f) = -F_-(w_{ij})\\, y_i(t_j^f) \\qquad (14)

  with ``j`` presynaptic (``source``) and ``i`` postsynaptic (``target``).
  ``PostPre`` is the additive case :math:`F_+ = \\nu_\\text{post}`,
  :math:`F_- = \\nu_\\text{pre}`; ``WeightDependentPostPre`` is the soft-bounded
  (multiplicative) case :math:`F_+ = \\nu_\\text{post}(w_\\max - w)`,
  :math:`F_- = \\nu_\\text{pre}(w - w_\\min)`. Traces follow Sect. 2.3: the
  accumulating trace (``traces_additive=True``) adds 1 per spike; the saturating
  trace with :math:`A = 1` (``traces_additive=False``) resets to 1 on each spike.
  ``Hebbian`` is the same trace machinery with both terms positive (BindsNET's
  own definition; no paper equation).

* Diehl & Cook STDP (``DiehlAndCook``): Diehl & Cook (2015), *Front. Comput.
  Neurosci.* 9:99, Sect. 2.3 "Learning": on each post-synaptic spike

  .. math::

     \\Delta w = \\eta\\,(x_\\text{pre} - x_\\text{tar})\\,(w_\\max - w)^\\mu

  with the pre-synaptic trace increased by 1 per spike and decaying
  exponentially; pre-synaptic spikes do not change the weight. The paper gives
  no numeric values for :math:`x_\\text{tar}` or :math:`\\mu`.

* Reward-modulated STDP (``MSTDP``, ``MSTDPET``): Florian (2007), *Neural
  Comput.* 19:1468-1502, discrete-time eqs. (3.9)-(3.12) and (2.7)-(2.8). Those
  rules are validated in ``test_mstdp_florian.py``; this file only records the
  equation numbers and the timing convention:
  :math:`w(t+\\delta t) = w(t) + \\gamma\\, r(t+\\delta t)\\, \\zeta(t)` (3.9), i.e.
  the reward supplied at a step multiplies the eligibility of the *previous*
  step (the default ``zero_lag=False``).

* R-max (``Rmax``): Vasilaki, Fremaux, Urbanczik, Senn & Gerstner (2009),
  *PLoS Comput. Biol.* 5(12):e1000586, eqs. (7), (8) and (13):

  .. math::

     \\dot w_{ij} = \\alpha (R - b)\\, \\delta(t - t_\\text{hit})\\, e_{ij}(t) \\qquad (7)

     \\dot e_{ij} = -e_{ij}/\\tau_e + \\frac{g'}{g}\\Big[Y_i(t) -
       \\frac{\\rho_i(t)}{1 + \\tau_c\\,\\rho_i(t)}\\Big] \\sum_f \\epsilon(t - t_j^f)
       \\qquad (8)

     \\rho_i = g(u_i) = \\rho_0 \\exp\\big((u_i - u_0)/\\Delta u\\big) \\qquad (13)

  :math:`\\tau_c = 0` is the strict policy-gradient rule and
  :math:`\\tau_c \\to \\infty` the naive Hebbian rule (Vasilaki et al., p. 3-4).
  For the exponential :math:`g` of (13), :math:`g'/g = 1/\\Delta u` is a constant
  absorbed into the learning rate (ibid.). BindsNET discretises (8) with a
  forward-Euler decay and the per-step spike probability
  :math:`p = 1 - e^{-\\rho\\,\\delta t}` in place of :math:`\\rho\\,\\delta t`.

Spikes forced with the ``clamp`` argument of ``Network.run`` (and spikes removed with
``unclamp``) are applied inside ``Nodes.forward`` before the spike trace is updated,
so they are seen by the learning rules exactly like naturally generated spikes.
``TestClampEntersTraces`` pins that; the STDP-window test fires the post-synaptic
neuron through a teacher input and repeats it with ``clamp``.
"""

import math

import pytest
import torch

from bindsnet.learning import (
    DiehlAndCook,
    Hebbian,
    MCC_learning,
    PostPre,
    Rmax,
    WeightDependentPostPre,
)
from bindsnet.models import DiehlAndCook2015
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.topology import (
    Connection,
    LocalConnection,
    MulticompartmentConnection,
    SparseConnection,
)
from bindsnet.network.topology_features import Weight

TOL = 1e-5


def _trace_step(trace, spikes, decay, additive):
    """Morrison et al. (2008) Sect. 2.3 trace, one time step."""
    trace = trace * decay
    if additive:
        return trace + spikes
    return torch.where(spikes > 0, torch.ones_like(trace), trace)


def _pair_stdp_reference(
    pre, post, w0, nu_pre, nu_post, dt, tc_trace, additive, f, wmin, wmax
):
    """
    Morrison et al. (2008) eqs. (11)-(14) in discrete time. ``pre``/``post`` are
    ``[T, n]`` 0/1 spike arrays; ``f(w)`` returns ``(F_minus(w), F_plus(w))``.
    Traces are updated before the weight change of the same step, matching the
    network's order (``Nodes.forward`` then ``Connection.update``).
    """
    w = w0.clone()
    x = torch.zeros(pre.shape[1])
    y = torch.zeros(post.shape[1])
    decay = math.exp(-dt / tc_trace)
    hist = []
    for t in range(pre.shape[0]):
        x = _trace_step(x, pre[t], decay, additive)
        y = _trace_step(y, post[t], decay, additive)
        f_minus, f_plus = f(w)
        w = w - nu_pre * f_minus * torch.outer(pre[t], y)  # (14): pre spike
        w = w + nu_post * f_plus * torch.outer(x, post[t])  # (13): post spike
        w = w.clamp(wmin, wmax)  # hard bounds, applied every step as in BindsNET
        hist.append(w.clone())
    return torch.stack(hist)


def _run_pair_rule(rule, dt, additive, wmin, wmax, seed=0, T=40, n_in=12, n_out=6):
    torch.manual_seed(seed)
    net = Network(dt=dt)
    net.add_layer(
        Input(n=n_in, traces=True, traces_additive=additive, tc_trace=20.0), "in"
    )
    net.add_layer(
        LIFNodes(n=n_out, traces=True, traces_additive=additive, tc_trace=20.0),
        "out",
    )
    w0 = 0.5 * torch.rand(n_in, n_out)
    conn = Connection(
        net.layers["in"],
        net.layers["out"],
        w=w0.clone(),
        nu=(1e-2, 3e-2),
        update_rule=rule,
        wmin=wmin,
        wmax=wmax,
    )
    net.add_connection(conn, "in", "out")
    # Strong drive so the LIF layer actually spikes.
    torch.manual_seed(seed + 1)
    pre = torch.bernoulli(0.5 * torch.ones(T, n_in))
    net.layers["out"].thresh.fill_(-60.0)
    w_hist, post_hist = [], []
    for t in range(T):
        net.run(inputs={"in": pre[t : t + 1].byte()}, time=dt)
        post_hist.append(net.layers["out"].s.view(-1).float().clone())
        w_hist.append(conn.w.detach().clone())
    post = torch.stack(post_hist)
    assert post.sum() > 0, "post-synaptic layer never spiked; test is vacuous"
    return w0, pre, post, torch.stack(w_hist), conn


class TestPairSTDPMorrison2008:
    @pytest.mark.parametrize("dt", [1.0, 0.5])
    @pytest.mark.parametrize("additive", [False, True])
    def test_postpre_is_additive_pair_stdp(self, dt, additive):
        w0, pre, post, w_b, conn = _run_pair_rule(PostPre, dt, additive, 0.0, 1.0)
        w_ref = _pair_stdp_reference(
            pre,
            post,
            w0,
            1e-2,
            3e-2,
            dt,
            20.0,
            additive,
            lambda w: (1.0, 1.0),
            0.0,
            1.0,
        )
        assert (w_b - w_ref).abs().max().item() < TOL

    @pytest.mark.parametrize("additive", [False, True])
    def test_weight_dependent_is_soft_bounded_pair_stdp(self, additive):
        wmin, wmax = 0.0, 1.0
        w0, pre, post, w_b, conn = _run_pair_rule(
            WeightDependentPostPre, 1.0, additive, wmin, wmax
        )
        w_ref = _pair_stdp_reference(
            pre,
            post,
            w0,
            1e-2,
            3e-2,
            1.0,
            20.0,
            additive,
            lambda w: (w - wmin, wmax - w),
            wmin,
            wmax,
        )
        assert (w_b - w_ref).abs().max().item() < TOL

    def test_hebbian_both_terms_potentiate(self):
        w0, pre, post, w_b, conn = _run_pair_rule(Hebbian, 1.0, False, 0.0, 1.0)
        w = w0.clone()
        x = torch.zeros(pre.shape[1])
        y = torch.zeros(post.shape[1])
        decay = math.exp(-1.0 / 20.0)
        hist = []
        for t in range(pre.shape[0]):
            x = _trace_step(x, pre[t], decay, False)
            y = _trace_step(y, post[t], decay, False)
            w = w + 1e-2 * torch.outer(pre[t], y) + 3e-2 * torch.outer(x, post[t])
            hist.append(w.clamp(0.0, 1.0).clone())
            w = w.clamp(0.0, 1.0)
        assert (w_b - torch.stack(hist)).abs().max().item() < TOL

    @pytest.mark.parametrize("drive", ["teacher", "clamp"])
    def test_stdp_window_sign_and_shape(self, drive):
        # Morrison (2008) eq. (10): pre-before-post potentiates by
        # F_+ exp(-|dt|/tau_+); post-before-pre depresses by F_- exp(-|dt|/tau_-).
        # The post neuron is fired either by a strong "teacher" input or by the
        # ``clamp`` argument of ``Network.run``; both must give the same window.
        tc = 20.0
        for delta in (1, 5, 15):
            for pre_first in (True, False):
                net = Network(dt=1.0)
                net.add_layer(Input(n=1, traces=True, tc_trace=tc), "in")
                net.add_layer(Input(n=1), "teacher")
                net.add_layer(LIFNodes(n=1, traces=True, tc_trace=tc), "out")
                conn = Connection(
                    net.layers["in"],
                    net.layers["out"],
                    w=torch.zeros(1, 1),  # no drive from the plastic synapse
                    nu=(1.0, 1.0),
                    update_rule=PostPre,
                    wmin=-10.0,
                    wmax=10.0,
                )
                net.add_connection(conn, "in", "out")
                net.add_connection(
                    Connection(
                        net.layers["teacher"],
                        net.layers["out"],
                        w=torch.full((1, 1), 100.0),
                    ),
                    "teacher",
                    "out",
                )
                T = 40
                pre = torch.zeros(T, 1, 1)
                teach = torch.zeros(T, 1, 1)
                if pre_first:
                    pre[10, 0, 0] = 1
                    teach[10 + delta - 1, 0, 0] = 1  # post fires one step later
                else:
                    teach[10 - 1, 0, 0] = 1
                    pre[10 + delta, 0, 0] = 1
                post_times = []
                for t in range(T):
                    if drive == "teacher":
                        net.run(
                            inputs={"in": pre[t].byte(), "teacher": teach[t].byte()},
                            time=1,
                        )
                    else:
                        # Force the post spike at the step the teacher would
                        # have fired it (one step after the teacher spike).
                        force = (
                            teach[t - 1, 0].bool() if t > 0 else torch.zeros(1).bool()
                        )
                        net.run(
                            inputs={
                                "in": pre[t].byte(),
                                "teacher": torch.zeros(1, 1).byte(),
                            },
                            time=1,
                            clamp={"out": force},
                        )
                    if net.layers["out"].s.any():
                        post_times.append(t)
                assert post_times == [10 + delta if pre_first else 10], post_times
                change = conn.w.item()
                expected = math.exp(-delta / tc) * (1 if pre_first else -1)
                assert abs(change - expected) < 1e-5, (delta, pre_first, change)

    def test_diehl_and_cook_2015_rule_is_not_postpre(self):
        # Diehl & Cook (2015), Methods "Learning": weights change only on
        # postsynaptic spikes, Delta w = eta (x_pre - x_tar) (w_max - w)^mu.
        # BindsNET's ``PostPre`` (used by ``DiehlAndCook2015``) instead has no
        # x_tar term and a depression term on presynaptic spikes. Pin that fact
        # so the deviation stays documented: a lone presynaptic spike changes
        # the weight under PostPre (it would not under Diehl & Cook's rule).
        net = Network(dt=1.0)
        net.add_layer(Input(n=1, traces=True), "in")
        net.add_layer(LIFNodes(n=1, traces=True), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=torch.full((1, 1), 0.5),
            nu=(1.0, 1.0),
            update_rule=PostPre,
            wmin=0.0,
            wmax=1.0,
        )
        net.add_connection(conn, "in", "out")
        net.layers["out"].x.fill_(0.3)  # a lingering post-synaptic trace
        pre = torch.zeros(3, 1, 1)
        pre[1, 0, 0] = 1
        net.run(inputs={"in": pre.byte()}, time=3)
        assert conn.w.item() < 0.5  # depressed by the pre spike alone


class TestMulticompartmentRulesMatchClassic:
    """The ``MCC_learning`` PostPre / Hebbian / DiehlAndCook must apply the same
    equations as the classic rules at any ``dt`` (the MCC PostPre used to scale
    its update by ``dt``; per-spike increments must not depend on the step)."""

    @pytest.mark.parametrize("dt", [1.0, 0.5])
    @pytest.mark.parametrize(
        "rule_pair",
        [
            (PostPre, MCC_learning.PostPre),
            (Hebbian, MCC_learning.Hebbian),
            (DiehlAndCook, MCC_learning.DiehlAndCook),
        ],
    )
    def test_same_weights_step_by_step(self, rule_pair, dt):
        classic, mcc = rule_pair
        rule_kw = {"x_tar": 0.3, "mu": 1.0} if classic is DiehlAndCook else {}
        torch.manual_seed(0)
        w0 = 0.5 * torch.rand(12, 6)
        torch.manual_seed(1)
        pre = torch.bernoulli(0.5 * torch.ones(40, 12)).byte()

        def build(use_mcc):
            net = Network(dt=dt)
            net.add_layer(Input(n=12, traces=True, traces_additive=True), "in")
            net.add_layer(LIFNodes(n=6, traces=True, thresh=-60.0), "out")
            if use_mcc:
                conn = MulticompartmentConnection(
                    net.layers["in"],
                    net.layers["out"],
                    device="cpu",
                    pipeline=[
                        Weight(
                            "w",
                            w0.clone(),
                            range=[0.0, 1.0],
                            nu=(1e-2, 3e-2),
                            learning_rule=mcc,
                            **rule_kw,
                        )
                    ],
                )
            else:
                conn = Connection(
                    net.layers["in"],
                    net.layers["out"],
                    w=w0.clone(),
                    nu=(1e-2, 3e-2),
                    update_rule=classic,
                    wmin=0.0,
                    wmax=1.0,
                    **rule_kw,
                )
            net.add_connection(conn, "in", "out")
            return net, conn

        net_a, conn_a = build(False)
        net_b, conn_b = build(True)
        for t in range(40):
            net_a.run(inputs={"in": pre[t : t + 1]}, time=dt)
            net_b.run(inputs={"in": pre[t : t + 1]}, time=dt)
            wa, wb = conn_a.w, conn_b.pipeline[0].value
            assert (wa - wb).abs().max().item() < TOL, t
        assert (conn_a.w - w0).abs().max().item() > 1e-3, "vacuous: no learning"

    def test_mcc_postpre_update_independent_of_dt(self):
        # One post spike with a pre trace of 1 must add exactly nu_post,
        # whatever the simulation step.
        for dt in (1.0, 0.5, 0.1):
            net = Network(dt=dt)
            net.add_layer(Input(n=1, traces=True), "in")
            net.add_layer(LIFNodes(n=1, traces=True), "out")
            conn = MulticompartmentConnection(
                net.layers["in"],
                net.layers["out"],
                device="cpu",
                pipeline=[
                    Weight(
                        "w",
                        torch.full((1, 1), 0.5),
                        range=[0.0, 1.0],
                        nu=(0.0, 0.1),
                        learning_rule=MCC_learning.PostPre,
                    )
                ],
            )
            net.add_connection(conn, "in", "out")
            net.layers["in"].x.fill_(1.0)
            net.layers["out"].s.fill_(True)
            conn.update(learning=True)
            assert conn.pipeline[0].value.item() == pytest.approx(0.6), dt


class TestRmaxVasilaki2009:
    @staticmethod
    def _build(tc_c, dt=1.0, seed=0, n_in=10, n_out=4):
        torch.manual_seed(seed)
        net = Network(dt=dt)
        net.add_layer(
            Input(n=n_in, traces=True, traces_additive=True, tc_trace=10.0), "in"
        )
        net.add_layer(SRM0Nodes(n=n_out, tc_decay=10.0, thresh=-55.0), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=2.0 * torch.rand(n_in, n_out),
            nu=1e-2,
            update_rule=Rmax,
            wmin=-10.0,
            wmax=10.0,
            tc_c=tc_c,
            tc_e_trace=25.0,
        )
        net.add_connection(conn, "in", "out")
        return net, conn

    def test_srm0_escape_rate_eq13(self):
        # rho = rho_0 exp((u - theta)/Delta u), spike probability 1 - exp(-rho dt).
        net, conn = self._build(5.0, dt=0.5)
        layer = net.layers["out"]
        torch.manual_seed(3)
        net.run(
            inputs={"in": torch.bernoulli(0.5 * torch.ones(5, 10)).byte()},
            time=2.5,
            reward=0.0,
        )
        rho = layer.rho_0 * torch.exp((layer.v - layer.thresh) / layer.d_thresh)
        kept = ~layer.s  # a neuron that spiked has its voltage reset already
        assert kept.any()
        assert torch.allclose(layer.rho[kept], rho[kept])
        assert torch.allclose(layer.s_prob, 1.0 - torch.exp(-layer.rho * 0.5))

    def test_srm0_after_a_spike(self):
        """By default a spike sets the voltage to -75 mV, 5 mV below rest, and there is no
        pause: input counts at once, and a spike may follow in the next step. So it is in
        Fig. 1A of the paper, where the voltage is the same after every spike. (In its
        eq. 11 a spike lowers the voltage by 5 mV instead.)

        Caught: a pause of 5 ms as the default, as before 0.4.1; one of a single step; a
        reset to -70 mV, as before 0.4.1; a voltage lowered by 5 mV.
        """
        steps, n = 200, 20
        layer = SRM0Nodes(n=n)
        layer.compute_decays(1.0)
        layer.set_batch_size(1)
        x = 8.0 * torch.rand(steps, 1, n, generator=torch.Generator().manual_seed(1))
        v, spikes = torch.full((1, n), -70.0), []
        for t in range(steps):
            v = math.exp(-1.0 / 10.0) * (v + 70.0) - 70.0 + x[t]
            p = 1.0 - torch.exp(-torch.exp((v + 50.0) / 5.0))
            torch.manual_seed(t)
            s = torch.rand_like(p) < p
            v = torch.where(s, torch.tensor(-75.0), v)
            torch.manual_seed(t)
            layer.forward(x[t].clone())
            assert torch.equal(layer.s, s), t
            assert torch.allclose(layer.v, v, rtol=0, atol=1e-4), t
            spikes.append(s)
        s = torch.cat(spikes)
        assert (s[1:] & s[:-1]).any()  # two in a row

    @pytest.mark.parametrize("tc_c", [0.0, 5.0, 1e9])
    @pytest.mark.parametrize("dt", [1.0, 0.5])
    def test_eligibility_and_update_eq7_eq8(self, tc_c, dt):
        net, conn = self._build(tc_c, dt=dt)
        src, tgt = net.layers["in"], net.layers["out"]
        w_ref = conn.w.detach().clone()
        e = torch.zeros_like(w_ref)
        torch.manual_seed(4)
        T = 30
        pre = torch.bernoulli(0.5 * torch.ones(T, 10)).byte()
        rewards = torch.randn(T)
        for t in range(T):
            net.run(inputs={"in": pre[t : t + 1]}, time=dt, reward=rewards[t].item())
            # Observed post-synaptic factors of this step (Y_i and rho_i dt as p_i).
            Y = tgt.s.view(-1).float()
            p = tgt.s_prob.view(-1)
            eps = src.x.view(-1)  # sum_f epsilon(t - t_j^f): additive pre trace
            # Eq. (8), forward Euler in dt, with rho dt -> p and tau_c rho -> (tau_c/dt) p.
            post_factor = Y - p / (1.0 + (tc_c / dt) * p)
            e = e * (1.0 - dt / 25.0) + torch.outer(eps, post_factor)
            # Eq. (7): the reward of this step gates the eligibility of this step.
            w_ref = (w_ref + 1e-2 * rewards[t] * e).clamp(-10.0, 10.0)
            assert (conn.w - w_ref).abs().max().item() < TOL, t

    def test_tc_c_limits(self):
        # tau_c = 0: post factor is Y - p (policy gradient, mean-zero in
        # expectation); tau_c -> inf: post factor is Y (naive Hebbian).
        net, conn = self._build(0.0)
        rule = conn.update_rule
        tgt = net.layers["out"]
        tgt.s = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
        tgt.s_prob = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
        net.layers["in"].x = torch.ones(1, 10)
        conn.update(reward=1.0, learning=True)
        expected = torch.tensor([1.0, 0.0, 1.0, 0.0]) - tgt.s_prob.view(-1)
        assert torch.allclose(rule.eligibility_trace[0], expected)

        net, conn = self._build(1e12)
        rule = conn.update_rule
        tgt = net.layers["out"]
        tgt.s = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
        tgt.s_prob = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
        net.layers["in"].x = torch.ones(1, 10)
        conn.update(reward=1.0, learning=True)
        assert torch.allclose(
            rule.eligibility_trace[0], torch.tensor([1.0, 0.0, 1.0, 0.0]), atol=1e-6
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs a GPU"
            ),
        ),
    ],
)
@pytest.mark.parametrize("sizes", [(4, 1), (1, 4), (4, 2)])
@pytest.mark.parametrize("conn_cls", [Connection, SparseConnection, LocalConnection])
class TestRmaxAnotherBatchSize:
    """The rule keeps one trace per sample from run to run, until a reset. (The same for
    ``MSTDP`` and ``MSTDPET``: ``test_mstdp_florian.py``.)"""

    @staticmethod
    def _build(conn_cls, device):
        torch.manual_seed(0)
        local = conn_cls is LocalConnection
        net = Network()
        net.add_layer(
            Input(
                shape=(1, 5, 5) if local else (12,), traces=True, traces_additive=True
            ),
            "in",
        )
        net.add_layer(SRM0Nodes(shape=(2, 3, 3) if local else (6,)), "out")
        if local:
            kw = dict(kernel_size=3, stride=1, n_filters=2)
        else:
            w = torch.rand(12, 6)
            kw = dict(w=w.to_sparse() if conn_cls is SparseConnection else w)
        kw.update(update_rule=Rmax, nu=1e-2, reduction=torch.sum)
        conn = conn_cls(net.layers["in"], net.layers["out"], **kw)
        if local:  # Its random weights come from numpy, not from the seed above.
            conn.w.data = torch.rand(conn.w.shape) * (conn.w != 0)
        net.add_connection(conn, "in", "out")
        net.to(device)
        return net, conn

    @staticmethod
    def _run(net, batch, seed):
        torch.manual_seed(seed)  # The target neurons fire at random.
        s = torch.rand(8, batch, *net.layers["in"].shape) < 0.5
        device = net.connections[("in", "out")].w.device
        net.run({"in": s.to(device)}, time=8, reward=1.0)

    def test_is_an_error_before_a_weight_changes(self, conn_cls, sizes, device):
        """Caught: no check. One sample after a batch was then added to the trace of every
        old sample, and learned several times too much without a message."""
        net, conn = self._build(conn_cls, device)
        self._run(net, sizes[0], seed=1)
        before = conn.w.detach().to_dense().clone()
        with pytest.raises(RuntimeError, match="Rmax .*reset_state_variables"):
            self._run(net, sizes[1], seed=2)
        assert torch.equal(conn.w.to_dense(), before)

    def test_works_after_a_reset(self, conn_cls, sizes, device):
        """As in a new network that starts with the same weights.

        Caught: a trace that outlives the reset.
        """
        net, conn = self._build(conn_cls, device)
        self._run(net, sizes[0], seed=1)
        net.reset_state_variables()
        fresh, twin = self._build(conn_cls, device)
        with torch.no_grad():
            twin.w.copy_(conn.w)
        before = conn.w.detach().to_dense().clone()
        self._run(net, sizes[1], seed=2)
        self._run(fresh, sizes[1], seed=2)
        torch.testing.assert_close(conn.w.to_dense(), twin.w.to_dense())
        assert not torch.allclose(conn.w.to_dense(), before)

    def test_is_allowed_without_learning(self, conn_cls, sizes, device):
        """A test with another batch size between two training runs.

        Caught: an error at every change of the batch size.
        """
        net, _ = self._build(conn_cls, device)
        self._run(net, sizes[0], seed=1)
        net.learning = False
        self._run(net, sizes[1], seed=2)
        net.learning = True
        self._run(net, sizes[0], seed=3)


class TestClampEntersTraces:
    """``clamp`` / ``unclamp`` spikes must be reflected in the spike traces."""

    @staticmethod
    def _layer_net():
        net = Network(dt=1.0)
        net.add_layer(Input(n=3), "in")
        net.add_layer(LIFNodes(n=3, traces=True, tc_trace=20.0), "out")
        net.add_connection(
            Connection(net.layers["in"], net.layers["out"], w=torch.zeros(3, 3)),
            "in",
            "out",
        )
        return net

    def test_clamped_spike_sets_trace(self):
        net = self._layer_net()
        mask = torch.tensor([True, False, False])
        net.run(inputs={"in": torch.zeros(1, 3).byte()}, time=1, clamp={"out": mask})
        assert torch.equal(net.layers["out"].s.view(-1), mask)
        assert torch.equal(net.layers["out"].x.view(-1), mask.float())
        # And it decays afterwards like any other spike.
        net.run(inputs={"in": torch.zeros(1, 3).byte()}, time=1)
        assert torch.allclose(
            net.layers["out"].x.view(-1), mask.float() * math.exp(-1.0 / 20.0)
        )

    def test_time_indexed_clamp(self):
        net = self._layer_net()
        mask = torch.zeros(4, 3, dtype=torch.bool)
        mask[2, 1] = True
        net.run(inputs={"in": torch.zeros(4, 3).byte()}, time=4, clamp={"out": mask})
        x = net.layers["out"].x.view(-1)
        assert x[1].item() == pytest.approx(math.exp(-1.0 / 20.0))
        assert x[0].item() == 0.0 and x[2].item() == 0.0

    def test_unclamped_spike_leaves_no_trace(self):
        net = self._layer_net()
        net.layers["out"].thresh.fill_(-64.0)
        net.run(
            inputs={"in": torch.ones(1, 3).byte()},
            time=1,
            injects_v={"out": 100.0 * torch.ones(3)},
            unclamp={"out": torch.tensor([False, False, True])},
        )
        s = net.layers["out"].s.view(-1)
        assert s[0] and s[1] and not s[2]
        assert torch.equal(net.layers["out"].x.view(-1), s.float())


class TestDiehlAndCook2015Rule:
    """``DiehlAndCook`` against Diehl & Cook (2015) Sect. 2.3."""

    @staticmethod
    def _reference(pre, post, w0, eta, x_tar, mu, wmax, dt, tc, additive):
        w = w0.clone()
        x = torch.zeros(pre.shape[1])
        decay = math.exp(-dt / tc)
        hist = []
        for t in range(pre.shape[0]):
            x = _trace_step(x, pre[t], decay, additive)
            # Post-synaptic spikes only: Delta w = eta (x_pre - x_tar) (w_max - w)^mu.
            dw = eta * torch.outer(x - x_tar, post[t]) * (wmax - w).clamp(min=0) ** mu
            w = (w + dw).clamp(0.0, wmax)
            hist.append(w.clone())
        return torch.stack(hist)

    @pytest.mark.parametrize("x_tar", [0.0, 0.3])
    @pytest.mark.parametrize("mu", [1.0, 0.5])
    @pytest.mark.parametrize("additive", [True, False])
    def test_matches_paper_rule(self, x_tar, mu, additive):
        dt, tc, wmax, eta = 1.0, 20.0, 1.0, 2e-2
        torch.manual_seed(0)
        net = Network(dt=dt)
        net.add_layer(
            Input(n=12, traces=True, traces_additive=additive, tc_trace=tc), "in"
        )
        net.add_layer(LIFNodes(n=6, traces=True, thresh=-60.0), "out")
        w0 = 0.5 * torch.rand(12, 6)
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=w0.clone(),
            nu=(0.0, eta),
            update_rule=DiehlAndCook,
            wmin=0.0,
            wmax=wmax,
            x_tar=x_tar,
            mu=mu,
        )
        net.add_connection(conn, "in", "out")
        torch.manual_seed(1)
        pre = torch.bernoulli(0.5 * torch.ones(40, 12))
        w_hist, post_hist = [], []
        for t in range(40):
            net.run(inputs={"in": pre[t : t + 1].byte()}, time=dt)
            post_hist.append(net.layers["out"].s.view(-1).float().clone())
            w_hist.append(conn.w.detach().clone())
        post = torch.stack(post_hist)
        assert post.sum() > 0
        w_ref = self._reference(pre, post, w0, eta, x_tar, mu, wmax, dt, tc, additive)
        assert (torch.stack(w_hist) - w_ref).abs().max().item() < TOL

    def test_pre_spike_alone_does_not_change_weight(self):
        net = Network(dt=1.0)
        net.add_layer(Input(n=1, traces=True, traces_additive=True), "in")
        net.add_layer(LIFNodes(n=1, traces=True), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=torch.full((1, 1), 0.5),
            nu=1.0,
            update_rule=DiehlAndCook,
            wmin=0.0,
            wmax=1.0,
            x_tar=0.5,
        )
        net.add_connection(conn, "in", "out")
        net.layers["out"].x.fill_(0.3)
        pre = torch.zeros(3, 1, 1)
        pre[1, 0, 0] = 1
        net.run(inputs={"in": pre.byte()}, time=3)
        assert conn.w.item() == 0.5

    def test_x_tar_depresses_silent_inputs(self):
        # A post spike with no recent pre spike depresses by eta * x_tar * (wmax - w).
        net = Network(dt=1.0)
        net.add_layer(Input(n=1, traces=True, traces_additive=True), "in")
        net.add_layer(LIFNodes(n=1, traces=True), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=torch.full((1, 1), 0.5),
            nu=0.1,
            update_rule=DiehlAndCook,
            wmin=0.0,
            wmax=1.0,
            x_tar=0.4,
            mu=1.0,
        )
        net.add_connection(conn, "in", "out")
        net.run(
            inputs={"in": torch.zeros(1, 1, 1).byte()},
            time=1,
            clamp={"out": torch.tensor([True])},
        )
        assert conn.w.item() == pytest.approx(0.5 - 0.1 * 0.4 * 0.5)

    def test_requires_finite_wmax(self):
        net = Network(dt=1.0)
        net.add_layer(Input(n=2, traces=True), "in")
        net.add_layer(LIFNodes(n=2, traces=True), "out")
        with pytest.raises(AssertionError):
            Connection(
                net.layers["in"], net.layers["out"], nu=0.1, update_rule=DiehlAndCook
            )

    def test_model_opt_in(self):
        torch.manual_seed(0)
        net = DiehlAndCook2015(
            n_inpt=16,
            n_neurons=4,
            inpt_shape=(1, 4, 4),
            learning_rule=MCC_learning.DiehlAndCook,
            learning_rule_kwargs={"x_tar": 0.2, "mu": 1.0},
        )
        rule = net.connections[("X", "Ae")].pipeline[0].learning_rule
        assert isinstance(rule, MCC_learning.DiehlAndCook)
        assert rule.x_tar == 0.2 and rule.mu == 1.0
        assert net.layers["X"].traces_additive  # the paper's accumulating trace
        w0 = net.connections[("X", "Ae")].pipeline[0].value.clone()
        net.run(
            inputs={"X": torch.bernoulli(0.5 * torch.ones(30, 1, 1, 4, 4)).byte()},
            time=30,
        )
        w = net.connections[("X", "Ae")].pipeline[0].value
        # (The model re-normalises each neuron's incoming weights to ``norm``
        # after a run, so only the sign and the change are checked here.)
        assert (w >= 0).all() and torch.isfinite(w).all() and not torch.equal(w, w0)
        # Default is unchanged: pair STDP with saturating traces.
        default = DiehlAndCook2015(n_inpt=16, n_neurons=4, inpt_shape=(1, 4, 4))
        assert isinstance(
            default.connections[("X", "Ae")].pipeline[0].learning_rule,
            MCC_learning.PostPre,
        )
        assert not default.layers["X"].traces_additive
