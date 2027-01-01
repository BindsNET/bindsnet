"""
Regression tests for the performance / memory changes to the per-timestep hot
paths. Every test pins the optimised code to the plain formula it replaced, so a
future change that alters the numerics is caught here.

Covered:

* ``MulticompartmentConnection`` can be moved with ``network.to(device)``
  (fixes a ``_apply`` signature mismatch that crashed the Diehl & Cook model).
* ``PostPre`` / ``Hebbian`` on dense ``Connection`` (classic and
  multicompartment) use one fused ``addmm_`` instead of materialising the
  ``[batch, source.n, target.n]`` outer product.
* ``LearningRule`` skips the ``w *= 1.0`` multiply when no weight decay is set.
* Local-connection rules scale rows directly instead of multiplying by an
  ``[n, n]`` identity matrix every timestep.
* Reward-modulated rules cache ``exp(-dt / tc)`` and their default learning
  rate tensors.
* Neuron models update their state buffers in place (same operations, same
  order) instead of re-assigning module attributes every step.
* ``rank_order`` encoding is vectorised.
* Convolutional and local connections normalize every kernel in one operation
  instead of a Python loop over kernels.
* Multicompartment ``MSTDP`` adds a batch's update to the weights in one ``addmm_``
  call instead of two, so that they are rounded once.
* A connection shape returns its output in the form of the target layer; before, it was
  flattened and the connection gave it that form.
* A local connection in 3D reads its kernels' inputs with one index instead of three
  ``unfold``. So does a convolution in 1D and 3D, on a GPU, with one thread, and for
  small results, unless ``unfold`` gives a view without a copy.
* Neuron models fill in the reset voltage, the refractory counter and the trace with
  ``torch.where`` on a GPU and for many neurons.
* On a GPU the input of a layer is the output of its first connection plus zero; before,
  that output was added to a tensor of zeros.
* ``TripletSTDP`` adds what source and target spikes change in one product instead of two.
"""

import itertools
import math
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import bindsnet
from bindsnet.encoding import rank_order
from bindsnet.learning import (
    MSTDP,
    MSTDPET,
    Hebbian,
    MCC_learning,
    PostPre,
    Rmax,
    WeightDependentPostPre,
)
from bindsnet.learning.learning import (
    _cached_decay,
    _dense_outer_update_ok,
    _reward_rates,
    _row_scale,
)
from bindsnet.models import DiehlAndCook2015
from bindsnet.network import Network, nodes
from bindsnet.network.nodes import (
    AdaptiveLIFNodes,
    CSRMNodes,
    CurrentLIFNodes,
    DiehlAndCookNodes,
    Input,
    IzhikevichNodes,
    LIFNodes,
    SRM0Nodes,
)
from bindsnet.network.shapes import Conv, Dense, Local, Mean
from bindsnet.network.topology import (
    Connection,
    Conv1dConnection,
    Conv2dConnection,
    Conv3dConnection,
    LocalConnection,
    LocalConnection1D,
    LocalConnection2D,
    LocalConnection3D,
    MCC_Conv1dConnection,
    MCC_Conv3dConnection,
    MulticompartmentConnection,
)
from bindsnet.network.topology_features import Bias, Mask, MeanField, Weight


def _dense_net(rule, batch_size=1, n_in=40, n_out=25, dt=1.0, seed=0, **kwargs):
    torch.manual_seed(seed)
    net = Network(dt=dt, batch_size=batch_size)
    net.add_layer(Input(n=n_in, traces=True), "in")
    net.add_layer(LIFNodes(n=n_out, traces=True), "out")
    conn = Connection(
        net.layers["in"],
        net.layers["out"],
        nu=kwargs.pop("nu", (1e-2, 2e-2)),
        update_rule=rule,
        wmin=0.0,
        wmax=1.0,
        **kwargs,
    )
    net.add_connection(conn, "in", "out")
    return net, conn


def _warm_up(net, steps=15, seed=1):
    """Run a few steps so traces and spikes are non-trivial, then return the
    snapshot needed by the reference formulas."""
    torch.manual_seed(seed)
    b = net.batch_size
    n_in = net.layers["in"].n
    inp = torch.bernoulli(0.4 * torch.rand(steps, b, n_in)).byte()
    net.run(inputs={"in": inp}, time=steps * net.dt)
    # Make sure both sides have spikes and traces in the snapshot.
    net.layers["in"].s = torch.bernoulli(0.5 * torch.ones(b, n_in)).bool()
    net.layers["out"].s = torch.bernoulli(
        0.5 * torch.ones(b, net.layers["out"].n)
    ).bool()
    net.layers["in"].x = torch.rand(b, n_in)
    net.layers["out"].x = torch.rand(b, net.layers["out"].n)
    return net


def _reference_outer(source, target, batch_size, reduction):
    """The un-fused formula: outer products over the batch, then the batch
    reduction (``squeeze`` for batch 1, ``sum`` otherwise)."""
    source_s = source.s.view(batch_size, -1).unsqueeze(2).float()
    source_x = source.x.view(batch_size, -1).unsqueeze(2)
    target_s = target.s.view(batch_size, -1).unsqueeze(1).float()
    target_x = target.x.view(batch_size, -1).unsqueeze(1)
    return (
        reduction(torch.bmm(source_s, target_x), dim=0),  # pre: s_pre x x_post
        reduction(torch.bmm(source_x, target_s), dim=0),  # post: x_pre x s_post
    )


def _assert_matches_fused(actual, expected):
    """Compare the fused ``addmm_`` result with the un-fused reference formula.

    Both sides call the BLAS library, whose kernel choice depends on the CPU. On
    some CPUs the two agree bit for bit; on others (GitHub's CI runners, September
    2026) they differ by float32 rounding. Accept that rounding (the same tolerance
    as the batch>1 cases) and report the size of any difference as a warning.
    """
    if torch.equal(actual, expected):
        return
    diff = (actual - expected).abs().max().item()
    warnings.warn(
        f"fused addmm_ differs from the reference formula by rounding only: "
        f"max abs diff {diff:.3e}"
    )
    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-7), diff


class TestMulticompartmentDeviceMove:
    def test_to_cpu_works(self):
        net = DiehlAndCook2015(n_inpt=16, n_neurons=4, inpt_shape=(1, 4, 4))
        net.to("cpu")  # crashed before: _apply() got an unexpected ``recurse``
        net.run(inputs={"X": torch.zeros(5, 1, 1, 4, 4).byte()}, time=5)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_to_cuda_moves_features(self):
        net = DiehlAndCook2015(n_inpt=16, n_neurons=4, inpt_shape=(1, 4, 4))
        net.to("cuda")
        for conn in net.connections.values():
            assert conn.pipeline[0].value.is_cuda
        net.run(inputs={"X": torch.zeros(5, 1, 1, 4, 4).byte().cuda()}, time=5)


class TestFusedOuterProductRules:
    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_postpre_matches_reference(self, batch_size):
        net, conn = _dense_net(PostPre, batch_size)
        _warm_up(net)
        rule = conn.update_rule
        w0 = conn.w.detach().clone()
        pre, post = _reference_outer(
            conn.source, conn.target, batch_size, rule.reduction
        )
        expected = (w0 - pre * rule.nu[0] + post * rule.nu[1]).clamp_(0.0, 1.0)

        conn.update(learning=True)

        if batch_size == 1:
            _assert_matches_fused(conn.w, expected)
        else:
            assert torch.allclose(conn.w, expected, rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_hebbian_matches_reference(self, batch_size):
        net, conn = _dense_net(Hebbian, batch_size)
        _warm_up(net)
        rule = conn.update_rule
        w0 = conn.w.detach().clone()
        pre, post = _reference_outer(
            conn.source, conn.target, batch_size, rule.reduction
        )
        expected = (w0 + rule.nu[0] * pre + rule.nu[1] * post).clamp_(0.0, 1.0)

        conn.update(learning=True)

        if batch_size == 1:
            _assert_matches_fused(conn.w, expected)
        else:
            assert torch.allclose(conn.w, expected, rtol=1e-6, atol=1e-7)

    def test_fused_path_predicate(self):
        # The fused ``addmm_`` path is only taken for dense float32 weights,
        # scalar learning rates and the two default batch reductions.
        net, conn = _dense_net(PostPre, 1)
        rule = conn.update_rule
        assert _dense_outer_update_ok(rule, conn.w)
        assert not _dense_outer_update_ok(rule, conn.w.to(torch.float64))
        assert not _dense_outer_update_ok(rule, conn.w.to_sparse())
        rule.reduction = torch.mean
        assert not _dense_outer_update_ok(rule, conn.w)
        rule.reduction = torch.sum
        rule.nu = torch.stack([torch.rand(40, 25), torch.rand(40, 25)])
        assert not _dense_outer_update_ok(rule, conn.w)

    def test_custom_reduction_falls_back_and_matches(self):
        net, conn = _dense_net(PostPre, 4, reduction=torch.mean)
        _warm_up(net)
        rule = conn.update_rule
        assert rule.reduction is torch.mean
        w0 = conn.w.detach().clone()
        pre, post = _reference_outer(conn.source, conn.target, 4, torch.mean)
        expected = (w0 - pre * rule.nu[0] + post * rule.nu[1]).clamp_(0.0, 1.0)

        conn.update(learning=True)
        assert torch.allclose(conn.w, expected, rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("dt", [1.0, 0.5])
    def test_mcc_postpre_matches_reference(self, dt):
        torch.manual_seed(0)
        net = Network(dt=dt)
        net.add_layer(Input(n=40, traces=True), "in")
        net.add_layer(LIFNodes(n=25, traces=True), "out")
        conn = MulticompartmentConnection(
            net.layers["in"],
            net.layers["out"],
            device="cpu",
            pipeline=[
                Weight(
                    "w",
                    0.3 * torch.rand(40, 25),
                    range=[0.0, 1.0],
                    nu=(1e-2, 2e-2),
                    learning_rule=MCC_learning.PostPre,
                )
            ],
        )
        net.add_connection(conn, "in", "out")
        _warm_up(net)
        rule = conn.pipeline[0].learning_rule
        w0 = conn.pipeline[0].value.detach().clone()
        pre, post = _reference_outer(conn.source, conn.target, 1, rule.reduction)
        # Per-spike increments: no dependence on dt (Morrison et al. 2008
        # eqs. 13-14; the former ``* dt`` factor was removed).
        expected = (w0 - pre * rule.nu[0] + post * rule.nu[1]).clamp_(0.0, 1.0)

        conn.update(learning=True)
        _assert_matches_fused(conn.pipeline[0].value, expected)

    def test_mcc_hebbian_matches_reference(self):
        torch.manual_seed(0)
        net = Network(dt=1.0)
        net.add_layer(Input(n=40, traces=True), "in")
        net.add_layer(LIFNodes(n=25, traces=True), "out")
        conn = MulticompartmentConnection(
            net.layers["in"],
            net.layers["out"],
            device="cpu",
            pipeline=[
                Weight(
                    "w",
                    0.3 * torch.rand(40, 25),
                    range=[0.0, 1.0],
                    nu=(1e-2, 2e-2),
                    learning_rule=MCC_learning.Hebbian,
                )
            ],
        )
        net.add_connection(conn, "in", "out")
        _warm_up(net)
        rule = conn.pipeline[0].learning_rule
        w0 = conn.pipeline[0].value.detach().clone()
        pre, post = _reference_outer(conn.source, conn.target, 1, rule.reduction)
        expected = (w0 + rule.nu[0] * pre + rule.nu[1] * post).clamp_(0.0, 1.0)

        conn.update(learning=True)
        _assert_matches_fused(conn.pipeline[0].value, expected)


class TestWeightDecay:
    def test_no_decay_leaves_weights_untouched(self):
        net, conn = _dense_net(PostPre, 1)
        assert conn.update_rule.weight_decay == 1.0
        w0 = conn.w.detach().clone()
        # No spikes and no traces: the only thing that could change ``w`` is decay.
        conn.update(learning=True)
        assert torch.equal(conn.w, w0)

    def test_decay_still_applied(self):
        net, conn = _dense_net(PostPre, 1, weight_decay=0.01)
        w0 = conn.w.detach().clone()
        conn.update(learning=True)
        assert torch.equal(conn.w, w0 * (1.0 - 0.01))


class TestLocalConnectionRules:
    def test_row_scale_equals_diagonal_bmm(self):
        torch.manual_seed(0)
        vec = torch.rand(3, 17, 1)
        mat = torch.rand(3, 17, 9)
        reference = torch.bmm(vec * torch.eye(17), mat)
        assert torch.equal(_row_scale(vec, mat), reference)
        assert torch.equal(_row_scale(vec.squeeze(2), mat), reference)

    @staticmethod
    def _local2d_net(rule, batch_size):
        torch.manual_seed(0)
        net = Network(dt=1.0, batch_size=batch_size)
        net.add_layer(Input(shape=[2, 8, 8], traces=True), "in")
        net.add_layer(LIFNodes(shape=[3, 3, 3], traces=True), "out")
        conn = LocalConnection2D(
            net.layers["in"],
            net.layers["out"],
            kernel_size=4,
            stride=2,
            n_filters=3,
            nu=(1e-2, 2e-2),
            update_rule=rule,
            wmin=0.0,
            wmax=1.0,
        )
        net.add_connection(conn, "in", "out")
        torch.manual_seed(1)
        inp = torch.bernoulli(0.4 * torch.rand(10, batch_size, 2, 8, 8)).byte()
        net.run(inputs={"in": inp}, time=10)
        net.layers["in"].s = torch.bernoulli(
            0.5 * torch.ones(batch_size, 2, 8, 8)
        ).bool()
        net.layers["out"].s = torch.bernoulli(
            0.5 * torch.ones(batch_size, 3, 3, 3)
        ).bool()
        net.layers["in"].x = torch.rand(batch_size, 2, 8, 8)
        net.layers["out"].x = torch.rand(batch_size, 3, 3, 3)
        return net, conn

    @staticmethod
    def _reference_local2d(conn, batch_size):
        """The previous implementation: diagonal matrices built with ``torch.eye``
        and multiplied with ``bmm``."""
        kh, kw = conn.kernel_size
        sh, sw = conn.stride
        c_in = conn.source.shape[0]
        n_out = conn.n_filters * conn.conv_size[0] * conn.conv_size[1]

        def unfold(t):
            return (
                t.float()
                .unfold(-2, kh, sh)
                .unfold(-2, kw, sw)
                .reshape(
                    batch_size, conn.conv_size[0] * conn.conv_size[1], c_in * kh * kw
                )
                .repeat(1, conn.n_filters, 1)
            )

        target_x = conn.target.x.reshape(batch_size, n_out, 1) * torch.eye(n_out)
        target_s = conn.target.s.float().reshape(batch_size, n_out, 1) * torch.eye(
            n_out
        )
        source_s, source_x = unfold(conn.source.s), unfold(conn.source.x)
        red = conn.update_rule.reduction
        pre = red(torch.bmm(target_x, source_s), dim=0).view(conn.w.size())
        post = red(torch.bmm(target_s, source_x), dim=0).view(conn.w.size())
        return pre, post

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_postpre_local2d_matches_diag_reference(self, batch_size):
        net, conn = self._local2d_net(PostPre, batch_size)
        nu = conn.update_rule.nu
        w0 = conn.w.detach().clone()
        pre, post = self._reference_local2d(conn, batch_size)
        expected = (w0 - nu[0] * pre + nu[1] * post).clamp_(0.0, 1.0)
        conn.update(learning=True)
        assert torch.equal(conn.w, expected)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_hebbian_local2d_matches_diag_reference(self, batch_size):
        net, conn = self._local2d_net(Hebbian, batch_size)
        nu = conn.update_rule.nu
        w0 = conn.w.detach().clone()
        pre, post = self._reference_local2d(conn, batch_size)
        expected = (w0 + nu[0] * pre + nu[1] * post).clamp_(0.0, 1.0)
        conn.update(learning=True)
        assert torch.equal(conn.w, expected)

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_weight_dependent_local2d_matches_diag_reference(self, batch_size):
        net, conn = self._local2d_net(WeightDependentPostPre, batch_size)
        nu = conn.update_rule.nu
        w0 = conn.w.detach().clone()
        pre, post = self._reference_local2d(conn, batch_size)
        update = -nu[0] * pre * (w0 - conn.wmin) + nu[1] * post * (conn.wmax - w0)
        expected = (w0 + update).clamp_(0.0, 1.0)
        conn.update(learning=True)
        assert torch.equal(conn.w, expected)

    @pytest.mark.parametrize(
        "rule", [PostPre, Hebbian, WeightDependentPostPre, MSTDP, MSTDPET]
    )
    @pytest.mark.parametrize("dim", [1, 2, 3])
    def test_all_local_rules_run(self, rule, dim):
        torch.manual_seed(0)
        net = Network(dt=1.0, batch_size=2)
        if dim == 1:
            in_shape, out_shape = [2, 12], [3, 5]
            conn_cls, k = LocalConnection1D, 4
        elif dim == 2:
            in_shape, out_shape = [2, 8, 8], [3, 3, 3]
            conn_cls, k = LocalConnection2D, 4
        else:
            in_shape, out_shape = [2, 6, 6, 6], [2, 2, 2, 2]
            conn_cls, k = LocalConnection3D, 4
        net.add_layer(Input(shape=in_shape, traces=True), "in")
        net.add_layer(LIFNodes(shape=out_shape, traces=True), "out")
        conn = conn_cls(
            net.layers["in"],
            net.layers["out"],
            kernel_size=k,
            stride=2,
            n_filters=out_shape[0],
            nu=(1e-2, 2e-2),
            update_rule=rule,
            wmin=0.0,
            wmax=1.0,
        )
        net.add_connection(conn, "in", "out")
        inp = torch.bernoulli(0.4 * torch.rand(20, 2, *in_shape)).byte()
        kw = {"reward": 0.5} if rule in (MSTDP, MSTDPET) else {}
        net.run(inputs={"in": inp}, time=20, **kw)
        assert torch.isfinite(conn.w).all()
        assert (conn.w >= 0).all() and (conn.w <= 1).all()
        if rule in (MSTDP, MSTDPET):
            # The traces are kept as vectors now, not diagonal matrices.
            r = conn.update_rule
            assert r.p_minus.shape == (2, net.layers["out"].n, 1)
            assert r.eligibility.shape == (2, *conn.w.shape)


class TestRewardRuleCaching:
    def test_cached_decay_matches_formula_and_tracks_changes(self):
        net, conn = _dense_net(MSTDP, 1, dt=0.5)
        rule = conn.update_rule
        d = _cached_decay(rule, "tc_plus")
        assert torch.equal(d, torch.exp(-0.5 / rule.tc_plus))
        assert _cached_decay(rule, "tc_plus") is d  # reused, not recomputed
        rule.tc_plus = torch.tensor(7.0)
        assert torch.equal(
            _cached_decay(rule, "tc_plus"), torch.exp(-0.5 / torch.tensor(7.0))
        )
        conn.dt = 2.0
        assert torch.equal(
            _cached_decay(rule, "tc_plus"), torch.exp(-2.0 / torch.tensor(7.0))
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    @pytest.mark.parametrize("rule", ["MSTDP", "MSTDPET"])
    def test_decay_on_a_gpu_is_the_number_of_the_cpu(self, rule):
        """The multicompartment rules take the factor that the older rules take, on every
        device. ``exp`` on a GPU gives another last bit for a third of these constants.

        Caught: the factor worked out on the GPU.
        """
        weight = Weight(
            "w", torch.rand(3, 2), learning_rule=getattr(MCC_learning, rule)
        )
        layers = Input(n=3, traces=True), LIFNodes(n=2, traces=True)
        conn = MulticompartmentConnection(*layers, "cpu", [weight]).to("cuda")
        rule = weight.learning_rule
        for conn.dt in (1.0, 0.1):
            for tc in torch.arange(1.0, 201.0):
                rule.tc_plus = rule.tc_minus = rule.tc_e_trace = tc
                MCC_learning._update_decays(rule)
                for name in ("plus", "minus", "e_trace"):
                    factor = getattr(rule, f"_decay_{name}")
                    assert factor.is_cuda
                    assert torch.equal(factor.cpu(), torch.exp(-conn.dt / tc)), tc

    def test_reward_rates_defaults_reused_and_overrides_honoured(self):
        net, conn = _dense_net(MSTDP, 1)
        rule = conn.update_rule
        ap, am = _reward_rates(rule, {}, torch.device("cpu"))
        assert ap.item() == 1.0 and am.item() == -1.0
        ap2, am2 = _reward_rates(rule, {}, torch.device("cpu"))
        assert ap2 is ap and am2 is am
        ap3, am3 = _reward_rates(
            rule, {"a_plus": 0.3, "a_minus": -0.2}, torch.device("cpu")
        )
        assert ap3.item() == pytest.approx(0.3) and am3.item() == pytest.approx(-0.2)

    @pytest.mark.parametrize("rule", [MSTDP, MSTDPET])
    def test_reward_rules_match_step_by_step_reference(self, rule):
        # From-scratch Florian (2007) reference with the default one-step lag,
        # run alongside the network on identical spike trains.
        torch.manual_seed(0)
        n_in, n_out, T, dt = 12, 7, 25, 0.5
        net = Network(dt=dt)
        net.add_layer(Input(n=n_in), "in")
        net.add_layer(LIFNodes(n=n_out), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            nu=1e-2,
            update_rule=rule,
            wmin=-5.0,
            wmax=5.0,
            w=0.5 * torch.rand(n_in, n_out),
        )
        net.add_connection(conn, "in", "out")
        w_ref = conn.w.detach().clone()
        r = conn.update_rule
        tc_plus, tc_minus, tc_e = float(r.tc_plus), float(r.tc_minus), 25.0
        inp = torch.bernoulli(0.4 * torch.rand(T, n_in)).byte()
        p_plus, p_minus = torch.zeros(n_in), torch.zeros(n_out)
        elig, e_trace = torch.zeros(n_in, n_out), torch.zeros(n_in, n_out)
        reward = 0.7
        for t in range(T):
            net.run(inputs={"in": inp[t : t + 1]}, time=dt, reward=reward)
            pre = net.layers["in"].s.view(-1).float()
            post = net.layers["out"].s.view(-1).float()
            if rule is MSTDP:
                w_ref += 1e-2 * reward * elig
            else:
                e_trace = e_trace * torch.exp(torch.tensor(-dt / tc_e)) + elig / tc_e
                w_ref += 1e-2 * dt * reward * e_trace
            p_plus = p_plus * torch.exp(torch.tensor(-dt / tc_plus)) + pre
            p_minus = p_minus * torch.exp(torch.tensor(-dt / tc_minus)) - post
            elig = torch.outer(p_plus, post) + torch.outer(pre, p_minus)
            w_ref.clamp_(-5.0, 5.0)
            assert torch.allclose(conn.w, w_ref, rtol=1e-5, atol=1e-6), t


class TestNodesInPlace:
    def test_lif_matches_explicit_simulation(self):
        torch.manual_seed(0)
        n, T, dt = 30, 40, 0.5
        layer = LIFNodes(n=n, traces=True, lbound=-70.0)
        net = Network(dt=dt)
        net.add_layer(Input(n=n), "in")
        net.add_layer(layer, "out")
        w = torch.diag(20.0 * torch.ones(n))
        net.add_connection(Connection(net.layers["in"], layer, w=w), "in", "out")
        inp = torch.bernoulli(0.6 * torch.rand(T, n)).byte()

        v = layer.rest * torch.ones(1, n)
        refrac = torch.zeros(1, n)
        x_trace = torch.zeros(1, n)
        decay = torch.exp(-torch.tensor(dt) / layer.tc_decay)
        trace_decay = torch.exp(-torch.tensor(dt) / layer.tc_trace)
        for t in range(T):
            net.run(inputs={"in": inp[t : t + 1]}, time=dt)
            # Synchronous update: the layer sees the input spikes of step t-1.
            prev = inp[t - 1].float() if t > 0 else torch.zeros(n)
            inj = (prev @ w).unsqueeze(0)
            v = decay * (v - layer.rest) + layer.rest
            inj.masked_fill_(refrac > 0, 0.0)
            refrac -= torch.tensor(dt)
            v += inj
            s = v >= layer.thresh
            refrac.masked_fill_(s, layer.refrac)
            v.masked_fill_(s, layer.reset)
            v.masked_fill_(v < -70.0, -70.0)
            x_trace *= trace_decay
            x_trace.masked_fill_(s, 1.0)
            assert torch.equal(layer.s, s), t
            assert torch.equal(layer.v, v), t
            assert torch.equal(layer.x, x_trace), t

    def test_diehl_and_cook_matches_explicit_simulation(self):
        torch.manual_seed(0)
        n, T = 20, 40
        layer = DiehlAndCookNodes(n=n, one_spike=False, theta_plus=0.05)
        net = Network(dt=1.0)
        net.add_layer(Input(n=n), "in")
        net.add_layer(layer, "out")
        w = torch.diag(15.0 * torch.ones(n))
        net.add_connection(Connection(net.layers["in"], layer, w=w), "in", "out")
        inp = torch.bernoulli(0.7 * torch.rand(T, n)).byte()

        v = layer.rest * torch.ones(1, n)
        refrac = torch.zeros(1, n)
        theta = torch.zeros(n)
        decay = torch.exp(-torch.tensor(1.0) / layer.tc_decay)
        theta_decay = torch.exp(-torch.tensor(1.0) / layer.tc_theta_decay)
        for t in range(T):
            net.run(inputs={"in": inp[t : t + 1]}, time=1)
            prev = inp[t - 1].float() if t > 0 else torch.zeros(n)
            inj = (prev @ w).unsqueeze(0)
            v = decay * (v - layer.rest) + layer.rest
            theta *= theta_decay
            v += (refrac <= 0).float() * inj
            refrac -= torch.tensor(1.0)
            s = v >= layer.thresh + theta
            refrac.masked_fill_(s, layer.refrac)
            v.masked_fill_(s, layer.reset)
            theta += layer.theta_plus * s.float().sum(0)
            assert torch.equal(layer.s, s), t
            assert torch.equal(layer.v, v), t
            assert torch.equal(layer.theta, theta), t

    @pytest.mark.parametrize(
        "node",
        [LIFNodes, CurrentLIFNodes, AdaptiveLIFNodes, DiehlAndCookNodes, SRM0Nodes],
    )
    def test_state_buffers_keep_identity_and_registration(self, node):
        torch.manual_seed(0)
        net = Network(dt=1.0)
        net.add_layer(Input(n=10), "in")
        layer = node(n=6, traces=True)
        net.add_layer(layer, "out")
        net.add_connection(
            Connection(net.layers["in"], layer, w=torch.rand(10, 6)), "in", "out"
        )
        v_before = layer.v
        net.run(inputs={"in": torch.ones(5, 10).byte()}, time=5)
        # In-place updates: same tensor object, still a registered buffer.
        assert layer.v is v_before
        assert "v" in dict(layer.named_buffers())
        assert torch.isfinite(layer.v).all()

    def test_izhikevich_runs_finite(self):
        torch.manual_seed(0)
        net = Network(dt=1.0)
        net.add_layer(Input(n=10), "in")
        layer = IzhikevichNodes(n=10, excitatory=0.8)
        net.add_layer(layer, "out")
        net.add_connection(
            Connection(net.layers["in"], layer, w=5.0 * torch.rand(10, 10)), "in", "out"
        )
        net.run(
            inputs={"in": torch.bernoulli(0.5 * torch.rand(30, 10)).byte()}, time=30
        )
        assert torch.isfinite(layer.v).all() and torch.isfinite(layer.u).all()


class TestRankOrderEncoding:
    def test_matches_loop_reference(self):
        torch.manual_seed(0)
        time = 25
        datum = torch.rand(6, 9) * torch.bernoulli(torch.full((6, 9), 0.7))
        datum[0, 0] = 1.0  # a guaranteed maximum -> earliest spike
        out = rank_order(datum.clone(), time=time, dt=1.0)

        # Previous per-neuron loop implementation.
        d = datum.flatten().clone()
        d /= d.max()
        times = torch.zeros(d.numel())
        times[d != 0] = 1 / d[d != 0]
        times *= time / times.max()
        times = torch.ceil(times).long()
        ref = torch.zeros(time, d.numel()).byte()
        for i in range(d.numel()):
            if 0 < times[i] < time:
                ref[times[i] - 1, i] = 1
        assert torch.equal(out, ref.reshape(time, 6, 9))
        assert out.dtype == torch.uint8


KERNEL_CONNECTIONS = [
    (Conv1dConnection, 1),
    (Conv2dConnection, 2),
    (Conv3dConnection, 3),
    (LocalConnection1D, 1),
    (LocalConnection2D, 2),
    (LocalConnection3D, 3),
]


class TestKernelNormalize:
    """One vectorised normalize per connection replaced a loop over kernels."""

    @staticmethod
    def _devices():
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    @staticmethod
    def _assert_matches_loop(actual, expected):
        # CPU agrees bit for bit. CUDA float32 sums one row and many rows in a
        # different order, so it may differ by rounding; report the size.
        if torch.equal(actual, expected):
            return
        assert actual.is_cuda, "CPU result must match the loop bit for bit"
        diff = (actual - expected).abs().max().item()
        warnings.warn(
            f"vectorised normalize differs from the loop by rounding only: "
            f"max abs diff {diff:.3e}"
        )
        assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-7), diff

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(("connection_type", "dimensions"), KERNEL_CONNECTIONS)
    def test_matches_loop_reference(self, connection_type, dimensions, dtype):
        for device in self._devices():
            torch.manual_seed(0)
            connection = connection_type(
                Input(shape=(2, *((6,) * dimensions))),
                LIFNodes(shape=(3, *((4,) * dimensions))),
                kernel_size=3,
                stride=1,
                n_filters=3,
                norm=0.4,
                w_dtype=dtype,
            ).to(device)
            with torch.no_grad():
                connection.w.copy_(torch.rand_like(connection.w) - 0.2)
            # Previous loop over kernels.
            ref = connection.w.clone()
            ref_view = ref.view(ref.shape[0] * ref.shape[1], -1)
            for fltr in range(ref_view.shape[0]):
                ref_view[fltr] *= 0.4 / ref_view[fltr].sum(0)
            parameter = connection.w
            connection.normalize()
            assert connection.w is parameter
            self._assert_matches_loop(connection.w, ref)

    def test_local_connection_matches_reference(self):
        for device in self._devices():
            torch.manual_seed(0)
            connection = LocalConnection(
                Input(shape=(1, 6, 6)),
                LIFNodes(shape=(3, 4, 4)),
                kernel_size=3,
                stride=1,
                n_filters=3,
                norm=0.4,
            ).to(device)
            ref = connection.w.clone()
            ref *= connection.norm / ref.sum(0).view(1, -1)
            connection.normalize()
            assert torch.equal(connection.w, ref)


class TestMccMstdpetBatched:
    """MCC_learning.MSTDPET keeps per-sample state ([batch, ...]) since 0.3.5."""

    @staticmethod
    def _rule(batch_size, reduction=None, n_in=12, n_out=7, dt=1.0):
        net = Network(dt=dt, batch_size=batch_size)
        net.add_layer(Input(n=n_in), "in")
        net.add_layer(LIFNodes(n=n_out), "out")
        conn = MulticompartmentConnection(
            net.layers["in"],
            net.layers["out"],
            device="cpu",
            pipeline=[
                Weight(
                    "w",
                    torch.zeros(n_in, n_out),
                    range=[-100.0, 100.0],
                    nu=(1e-2, 1e-2),
                    reduction=reduction,
                    learning_rule=MCC_learning.MSTDPET,
                )
            ],
        )
        net.add_connection(conn, "in", "out")
        return conn

    @staticmethod
    def _spikes(steps, batch_size, n, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.rand(steps, batch_size, n, generator=g) < 0.3

    def _run(self, conn, pre, post, rewards):
        for t in range(pre.size(0)):
            conn.source.s = pre[t]
            conn.target.s = post[t]
            conn.update(learning=True, reward=rewards[t])
        return conn.pipeline[0].value.detach().clone()

    @pytest.mark.parametrize("dt", [1.0, 0.5])
    def test_batch1_matches_unbatched_formula(self, dt):
        """Batch 1 is bit-identical to the former one-dimensional code
        (Florian 2007 eqs. 2.7-2.8 with ``torch.outer``).

        Caught: dropping ``self.connection.dt`` from the weight update.
        """
        steps, n_in, n_out = 30, 12, 7
        conn = self._rule(1, dt=dt)
        rule = conn.pipeline[0].learning_rule
        pre = self._spikes(steps, 1, n_in, 1)
        post = self._spikes(steps, 1, n_out, 2)
        rewards = torch.linspace(-1.0, 1.0, steps).tolist()
        w = self._run(conn, pre, post, rewards)

        decay_plus = torch.exp(-dt / torch.tensor(20.0))
        decay_minus = torch.exp(-dt / torch.tensor(20.0))
        decay_e = torch.exp(-dt / torch.tensor(25.0))
        p_plus, p_minus = torch.zeros(n_in), torch.zeros(n_out)
        elig, trace = torch.zeros(n_in, n_out), torch.zeros(n_in, n_out)
        ref = torch.zeros(n_in, n_out)
        for t in range(steps):
            s_pre, s_post = pre[t].view(-1).float(), post[t].view(-1).float()
            trace *= decay_e
            trace += elig / torch.tensor(25.0)
            ref += rule.nu[0] * dt * rewards[t] * trace
            ref.clamp_(-100.0, 100.0)
            p_plus *= decay_plus
            p_plus += torch.tensor(1.0) * s_pre
            p_minus *= decay_minus
            p_minus += torch.tensor(-1.0) * s_post
            elig = torch.outer(p_plus, s_post) + torch.outer(s_pre, p_minus)
        assert torch.equal(w, ref)

    def test_batch_sum_equals_sum_of_single_samples(self):
        """Traces depend only on spikes, so with reduction=sum the batch-2 weight
        change is the sum of each sample's change alone. Floats agree to batch
        summation order (rtol 1e-6, atol 1e-7; CLAUDE.md performance rule).

        Caught: using only the first sample's update instead of the reduction.
        """
        steps, n_in, n_out = 30, 12, 7
        pre = self._spikes(steps, 2, n_in, 3)
        post = self._spikes(steps, 2, n_out, 4)
        rewards = [0.5] * steps
        both = self._run(self._rule(2, torch.sum), pre, post, rewards)
        alone = sum(
            self._run(
                self._rule(1, torch.sum), pre[:, i : i + 1], post[:, i : i + 1], rewards
            )
            for i in range(2)
        )
        assert both.abs().max() > 0
        assert torch.allclose(both, alone, rtol=1e-6, atol=1e-7)


def test_rmax_batch_sum_equals_sum_of_single_samples():
    """Rmax traces depend only on spikes, spike probabilities and input traces,
    so with reduction=sum the batch-2 weight change is the sum of each sample's
    change alone (Vasilaki et al. 2009 eq. 13 per sample). Floats agree to batch
    summation order (rtol 1e-6, atol 1e-7; CLAUDE.md performance rule).

    Caught: using only the first sample's update instead of the reduction.
    """
    steps, n_in, n_out = 30, 12, 7
    g = torch.Generator().manual_seed(5)
    x = torch.rand(steps, 2, n_in, generator=g)
    prob = torch.rand(steps, 2, n_out, generator=g) * 0.5
    spikes = torch.rand(steps, 2, n_out, generator=g) < prob

    def run(batch):
        net = Network(dt=1.0, batch_size=len(batch))
        net.add_layer(Input(n=n_in, traces=True, traces_additive=True), "in")
        net.add_layer(SRM0Nodes(n=n_out), "out")
        conn = Connection(
            net.layers["in"],
            net.layers["out"],
            w=torch.zeros(n_in, n_out),
            update_rule=Rmax,
            nu=1e-2,
            reduction=torch.sum,
        )
        net.add_connection(conn, "in", "out")
        for t in range(steps):
            conn.source.x = x[t, batch]
            conn.target.s_prob = prob[t, batch]
            conn.target.s = spikes[t, batch]
            conn.update(learning=True, reward=0.5)
        return conn.w.detach().clone()

    both = run([0, 1])
    alone = run([0]) + run([1])
    assert both.abs().max() > 0
    assert torch.allclose(both, alone, rtol=1e-6, atol=1e-7)


def test_mcc_mstdpet_sparse_copies_learn_like_dense():
    """A sparse MCC weight keeps one copy per sample; MSTDPET gives every copy the
    batch's shared update, equal to the dense weights (to summation order).

    Caught: per-sample sparse updates (each copy learned only from its sample).
    """
    T = TestMccMstdpetBatched
    steps, batch = 30, 3
    pre, post = T._spikes(steps, batch, 12, 7), T._spikes(steps, batch, 7, 8)
    results = []
    for sparse in (False, True):
        net = Network(dt=1.0, batch_size=batch)
        net.add_layer(Input(n=12), "in")
        net.add_layer(LIFNodes(n=7), "out")
        w = torch.zeros(12, 7) + 0.5
        conn = MulticompartmentConnection(
            net.layers["in"],
            net.layers["out"],
            device="cpu",
            pipeline=[
                Weight(
                    "w",
                    w.unsqueeze(0).repeat(batch, 1, 1) if sparse else w,
                    range=[-100.0, 100.0],
                    nu=(1e-2, 1e-2),
                    reduction=torch.sum,
                    learning_rule=MCC_learning.MSTDPET,
                    sparse=sparse,
                    batch_size=batch,
                )
            ],
        )
        net.add_connection(conn, "in", "out")
        value = T()._run(conn, pre, post, [0.5] * steps)
        results.append(value.to_dense() if value.is_sparse else value)
    dense, copies = results
    assert not torch.equal(dense, torch.full_like(dense, 0.5))
    for copy in copies:
        assert torch.allclose(copy, dense, rtol=1e-6, atol=1e-7)


def _dtype_net(rule, kind):
    torch.manual_seed(42)
    net = Network(dt=1.0, batch_size=2)
    if kind == "conv2d":
        net.add_layer(Input(shape=[1, 8, 8], traces=True), "in")
        net.add_layer(LIFNodes(shape=[2, 6, 6], traces=True), "out")
        conn = Conv2dConnection(
            net.layers["in"],
            net.layers["out"],
            kernel_size=3,
            n_filters=2,
            update_rule=rule,
            nu=(1e-2, 1e-2),
            wmin=-10.0,
            wmax=10.0,
        )
        conn.w.data = 3.0 * torch.rand_like(conn.w)
        net.add_connection(conn, "in", "out")
        return net, conn, lambda: conn.w, [1, 8, 8]
    net.add_layer(Input(n=30, traces=True), "in")
    net.add_layer(LIFNodes(n=10, traces=True), "out")
    if kind == "mcc":
        weight = Weight(
            "w",
            2.0 * torch.rand(30, 10),
            range=[-10.0, 10.0],
            nu=(1e-2, 1e-2),
            learning_rule=rule,
        )
        conn = MulticompartmentConnection(
            net.layers["in"], net.layers["out"], device="cpu", pipeline=[weight]
        )
        net.add_connection(conn, "in", "out")
        return net, conn, lambda: weight.value, [30]
    conn = Connection(
        net.layers["in"],
        net.layers["out"],
        w=2.0 * torch.rand(30, 10),
        update_rule=rule,
        nu=(1e-2, 1e-2),
        wmin=-10.0,
        wmax=10.0,
    )
    net.add_connection(conn, "in", "out")
    return net, conn, lambda: conn.w, [30]


@pytest.mark.parametrize(
    "rule, kind",
    [
        (PostPre, "dense"),
        (WeightDependentPostPre, "dense"),
        (Hebbian, "dense"),
        (MSTDP, "dense"),
        (MSTDPET, "dense"),
        (PostPre, "conv2d"),
        (MCC_learning.PostPre, "mcc"),
    ],
)
def test_input_dtype_weight_equivalence(rule, kind):
    """The same 0/1 input as uint8, bool or float32 gives bit-identical weights,
    output spikes and voltages (users pass all three; encoders return uint8 or bool
    depending on ``spike_dtype``)."""
    torch.manual_seed(0)
    base_input = torch.rand(40, 2, *_dtype_net(rule, kind)[3]) > 0.5
    kw = {"reward": 0.7} if rule in (MSTDP, MSTDPET) else {}
    results = {}
    for dtype in (torch.uint8, torch.bool, torch.float32):
        net, conn, weights, _ = _dtype_net(rule, kind)
        w0 = weights().clone()
        n_spikes = 0
        for t in range(40):
            net.run(inputs={"in": base_input[t : t + 1].to(dtype)}, time=1, **kw)
            n_spikes += int(net.layers["out"].s.sum())
        results[dtype] = (weights().clone(), net.layers["out"].v.clone())
        assert n_spikes > 0, "output never spiked: the comparison would be empty"
        assert not torch.equal(weights(), w0), "weights never changed"
    for dtype in (torch.bool, torch.float32):
        assert torch.equal(results[dtype][0], results[torch.uint8][0])
        assert torch.equal(results[dtype][1], results[torch.uint8][1])


def test_input_passes_real_values_unchanged():
    """Input.forward passes real-valued tensors through without casting (conversion
    from ANNs and RepeatEncoder feed real values into Input)."""
    inp = Input(n=4)
    x = torch.tensor([[0.25, -1.5, 0.0, 3.75]], dtype=torch.float32)
    inp.forward(x)
    assert inp.s.dtype == torch.float32
    assert torch.equal(inp.s, x)


def _features(name, shape, batch):
    """New features of a pipeline, the same ones for the same name."""
    g = torch.Generator().manual_seed(7)

    def value(*front):
        return torch.rand((*front, *shape), generator=g) - 0.3

    if name == "weight per sample":
        return [Weight("w", value(batch))]
    if name == "sparse":
        return [Weight("w", value() * (value() > 0), sparse=True)]
    if name == "number":
        return [Weight("w", value()), Bias("b", torch.tensor(0.1))]
    if name == "offset per sample":
        return [Weight("w", value()), Bias("b", value(batch))]
    mean = [MeanField()] if name.startswith("mean") else []
    offset = [Bias("b", value())] if name.endswith("offset") else []
    return [*mean, Weight("w", value()), *offset, Mask("m", value() > 0)]


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("window", [None, "outputs", "spikes"])
@pytest.mark.parametrize(
    "topology, name",
    [
        *((Dense, n) for n in ("weight", "offset", "number", "sparse")),
        *((Dense, n) for n in ("weight per sample", "offset per sample")),
        *((Dense, n) for n in ("mean", "mean and offset")),
        *((Mean, n) for n in ("weight", "offset", "weight per sample")),
        pytest.param(lambda: Mean(shared=True), "offset", id="one mean-offset"),
    ],
)
def test_output_has_the_form_of_the_target_layer(topology, name, window, batch):
    """For a layer of shape (3, 4), the output is what a flat layer of 12 gets, in that
    form; ``activity`` is that of the newest step, flat.

    Caught: a mean without its extra dimension; an offset left flat; ``activity`` in the
    form of the layer, or of the first step of a window.
    """
    g, runs = torch.Generator().manual_seed(1), []
    steps = torch.rand(4, batch, 7, generator=g) < 0.5
    for form in ((3, 4), (12,)):
        target = LIFNodes(shape=form) if window is None else CSRMNodes(shape=form)
        layers = Input(n=7), target
        for layer in layers:
            layer.compute_decays(1.0)
            layer.set_batch_size(batch)
        conn = MulticompartmentConnection(
            *layers, "cpu", [], traces=True, topology=topology()
        )
        for feature in _features(name, conn.topology.param_shape, batch):
            conn.append_pipeline(feature)
        conn.dt, conn._old_habits = 1.0, window == "spikes"
        step = conn.compute if window is None else conn.compute_window
        runs.append([(step(s), conn.activity) for s in steps])
    for (out, activity), (flat, flat_activity) in zip(*runs, strict=True):
        assert flat.any() and torch.equal(out, flat.unflatten(-1, (3, 4)))
        newest = flat if window is None else flat[:, -1]
        assert torch.equal(activity, flat_activity) and torch.equal(activity, newest)


@pytest.mark.parametrize("batch", [1, 3])
def test_convolution_output_equals_the_flat_formula(batch):
    """Before, the output of the convolution was flattened, the offset added to it flat,
    and the sum given the form of the layer.

    Caught: ``activity`` in the form of the layer; the offset added before the bias.
    """
    g = torch.Generator().manual_seed(1)
    s = (torch.rand(batch, 2, 6, 5, generator=g) < 0.5).float()
    w, extra = (torch.rand(3, 2, 3, 2, generator=g) for _ in range(2))
    layers = Input(shape=(2, 6, 5)), LIFNodes(shape=(3, 4, 4))
    features = [Weight("w", w.clone()), Bias("b", extra.clone())]
    conn = MulticompartmentConnection(
        *layers, "cpu", features, traces=True, topology=Conv((3, 2))
    )
    conn.dt = 1.0
    flat = F.conv2d(s, w).flatten(1) + F.conv2d(torch.ones(1, 2, 6, 5), extra).flatten(
        1
    )
    assert torch.equal(conn.compute(s), flat.view(batch, 3, 4, 4))
    assert torch.equal(conn.activity, flat)


class TestLocalWindows:
    """What the kernels of ``Local`` read in 3D, against the inputs of every kernel picked
    one location at a time."""

    SIZE, KERNEL, STRIDE = (2, 7, 6, 5), (2, 3, 4), (3, 2, 1)
    FILTERS = 3

    def _picked(self, x):
        """``[batch, channels, locations, kernel]``"""
        x = x.view(-1, *self.SIZE)
        sizes = zip(self.SIZE[1:], self.KERNEL, self.STRIDE)
        starts = (range(0, n - k + 1, step) for n, k, step in sizes)
        windows = (
            x[(..., *(slice(a, a + k) for a, k in zip(at, self.KERNEL)))].flatten(-3)
            for at in itertools.product(*starts)
        )
        return torch.stack(list(windows), 2)

    def _shape(self):
        source = Input(shape=self.SIZE)
        locations = self._picked(torch.arange(source.n)).shape[2]
        shape = Local(self.KERNEL, self.STRIDE, self.FILTERS)
        shape.bind(source, LIFNodes(n=self.FILTERS * locations))
        return shape

    @pytest.mark.parametrize("threads", [1, 2])
    @pytest.mark.parametrize("batch", [1, 4, 100])
    def test_same_bits(self, batch, threads):
        """On both ways to read, which the number of threads and of samples decides.

        Caught: the last two sizes of the kernel exchanged in the index; the places of one
        way moved by one.
        """
        before = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            self._compare(batch)
        finally:
            torch.set_num_threads(before)

    def _compare(self, batch):
        shape, g = self._shape(), torch.Generator().manual_seed(0)
        pre = torch.rand(batch, shape.source.n, generator=g)
        post = torch.rand(batch, shape.target.n, generator=g)
        want = self._picked(pre).repeat(1, 1, self.FILTERS, 1) * post[:, None, :, None]
        assert torch.equal(shape.corr(pre, post), want)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_index_follows_the_device(self):
        """The same shape on the GPU, on the CPU and on the GPU again.

        Caught: the index kept on the first device.
        """
        shape, g = self._shape(), torch.Generator().manual_seed(0)
        pre = torch.rand(2, shape.source.n, generator=g)
        post = torch.ones(2, shape.target.n)
        for device in ("cuda", "cpu", "cuda"):
            got = shape.corr(pre.to(device), post.to(device))
            want = self._picked(pre).repeat(1, 1, self.FILTERS, 1)
            assert got.device.type == device and torch.equal(got.cpu(), want)


class TestMccMstdpBatched:
    """Above batch size 1, MCC_learning.MSTDP adds both halves of its update to the
    weights in one ``addmm_`` call (0.4.0). Both tests drive the rule with fixed random
    spikes, so rounding cannot change what fires."""

    N_IN, N_OUT, NU = 40, 12, 1e-3

    def _learn(self, cls, w0, pre, post, rewards):
        """Final weights of the old (``Connection``) or the multicompartment rule."""
        net = Network(dt=1.0, batch_size=pre.size(1))
        net.add_layer(Input(n=self.N_IN), "in")
        net.add_layer(LIFNodes(n=self.N_OUT), "out")
        source, target = net.layers["in"], net.layers["out"]
        nu = (self.NU, self.NU)
        if cls is Connection:
            conn = Connection(source, target, w=w0.clone(), nu=nu, update_rule=MSTDP)
        else:
            feature = Weight(
                "w",
                w0.clone(),
                range=[-100.0, 100.0],
                nu=nu,
                learning_rule=MCC_learning.MSTDP,
            )
            conn = MulticompartmentConnection(
                source, target, device="cpu", pipeline=[feature]
            )
        net.add_connection(conn, "in", "out")
        for t in range(len(pre)):
            source.s, target.s = pre[t], post[t]
            conn.update(learning=True, reward=rewards[t])
        w = conn.w if cls is Connection else conn.pipeline[0].value
        assert w.dtype == torch.float32
        return w.detach().clone()

    def _exact(self, w0, pre, post, rewards):
        """Florian 2007, eqs. 3.9-3.12, from scratch in double precision, summed over
        the batch: the reward of a step multiplies the eligibility of the step before.
        """
        decay = torch.exp(torch.tensor(-1.0 / 20.0, dtype=torch.float64))
        batch = pre.size(1)
        w = w0.double()
        p_plus = torch.zeros(batch, self.N_IN, dtype=torch.float64)
        p_minus = torch.zeros(batch, self.N_OUT, dtype=torch.float64)
        eligibility = torch.zeros(self.N_IN, self.N_OUT, dtype=torch.float64)
        for t in range(len(pre)):
            s_pre, s_post = pre[t].double(), post[t].double()
            w = w + self.NU * rewards[t] * eligibility
            p_plus = p_plus * decay + s_pre
            p_minus = p_minus * decay - s_post
            eligibility = torch.einsum("bi,bj->ij", p_plus, s_post)
            eligibility = eligibility + torch.einsum("bi,bj->ij", s_pre, p_minus)
        return w

    def _data(self, steps, batch):
        g = torch.Generator().manual_seed(11)
        w0 = torch.rand(self.N_IN, self.N_OUT, generator=g)
        pre = torch.rand(steps, batch, self.N_IN, generator=g) < 0.3
        post = torch.rand(steps, batch, self.N_OUT, generator=g) < 0.13
        rewards = (2.0 * torch.rand(steps, generator=g) - 1.0).tolist()
        return w0, pre, post, rewards

    @pytest.mark.parametrize("batch", [1, 2, 5])
    def test_matches_formula(self, batch):
        """Both the one-sample path (two calls) and the batch path (one call).

        Caught: the two factors of the second half stacked in the other order.
        """
        w0, *data = self._data(60, batch)
        exact = self._exact(w0, *data)
        assert (exact - w0).abs().max() > 1e-3
        w = self._learn(MulticompartmentConnection, w0, *data)
        assert torch.allclose(w.double(), exact, rtol=0.0, atol=2e-6)

    def rounding_ratio(self):
        """Error of the multicompartment rule against double precision, divided by the
        old rule's (root mean square over the weights)."""
        w0, *data = self._data(1000, 64)
        exact = self._exact(w0, *data)
        old, new = (
            (self._learn(cls, w0, *data).double() - exact).pow(2).mean().sqrt().item()
            for cls in (Connection, MulticompartmentConnection)
        )
        assert old > 0
        return new / old

    @pytest.mark.skipif(not torch.backends.mkl.is_available(), reason="needs MKL")
    def test_rounds_like_the_old_rule(self):
        """The rounding error is at most 1.2 times the old rule's (the limit set for the
        100,000-step runs of December 2026; there: 1.54 with two calls, 1.03 with one).

        Run in its own process, on the code path MKL picks by itself. On the path that
        ``conftest.py`` pins for the goldens (``MKL_CBWR=COMPATIBLE``) one call can round
        as badly as two: ratio 2.6 to 4.4 here, by number of threads.

        Caught: the update added in two calls (ratio 1.46 here, against 1.04).
        """
        env = {k: v for k, v in os.environ.items() if k != "MKL_CBWR"}
        roots = (Path(bindsnet.__file__).parents[1], Path(__file__).parent)
        env["PYTHONPATH"] = os.pathsep.join(map(str, roots))
        name = type(self).__name__
        code = f"from {Path(__file__).stem} import {name} as T; print(T().rounding_ratio())"
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert run.returncode == 0, run.stderr
        ratio = float(run.stdout)
        assert ratio <= 1.2, f"rounding error {ratio:.2f} times the old rule's"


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
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("tc_c", [0.0, 5.0, float("inf"), "per target neuron"])
@pytest.mark.parametrize("reward", ["number", "0-d", "0-d, there", "sample", "target"])
def test_mcc_rmax_step_is_the_plain_formula(reward, tc_c, batch, device):
    """The step of ``MCC_learning.Rmax`` puts the factor ``nu * reward`` into the sum and
    works out the spikes minus their expected number in one call. Here against the plain
    formula, up to rounding; ``test_same_as_the_old_rule`` in ``test_rule_rmax.py`` pins
    the bits for one sample on a CPU.

    Caught: the reward left out of the sum; the first sample counted for all; the
    expected number of spikes added instead of subtracted; every neuron treated as one
    with an infinite ``tc_c`` as soon as one has it.
    """
    g = torch.Generator().manual_seed(8)
    if tc_c == "per target neuron":
        tc_c = torch.tensor([0.0, 5.0, float("inf"), 5.0, 0.0, float("inf"), 2.0])
    net = Network(dt=1.0, batch_size=batch)
    net.add_layer(Input(n=12, traces=True, traces_additive=True), "in")
    net.add_layer(SRM0Nodes(n=7), "out")
    w = torch.rand(12, 7, generator=g)
    rates, tc_e = (1e-2, 1e-2), 25.0
    rule = dict(learning_rule=MCC_learning.Rmax, nu=rates, tc_c=tc_c, tc_e_trace=tc_e)
    conn = MulticompartmentConnection(
        net.layers["in"], net.layers["out"], "cpu", [Weight("w", w.clone(), **rule)]
    )
    net.add_connection(conn, "in", "out")
    net.to(device)
    given = {
        "number": 0.7,
        "0-d": torch.tensor(0.7),
        "0-d, there": torch.tensor(0.7, device=device),
        "sample": torch.rand(batch, 1, 1, generator=g).to(device),
        "target": torch.rand(7, generator=g).to(device),
    }[reward]
    w, start = w.to(device), w.to(device)
    trace = torch.zeros(batch, 12, 7, device=device)
    for _ in range(20):
        x = torch.rand(batch, 12, generator=g).to(device)
        p = torch.rand(batch, 7, generator=g).to(device) * (torch.arange(7) > 0).to(
            device
        )
        s = torch.rand(batch, 7, generator=g).to(device) < p
        conn.source.x, conn.target.s_prob, conn.target.s = x, p, s
        conn.compute(torch.zeros(batch, 12, dtype=torch.bool, device=device))
        conn.update(learning=True, reward=given)

        expected = p / (1.0 + torch.as_tensor(tc_c, device=device) * p)
        expected[p == 0] = 0.0
        post = s.float() - expected
        trace = trace * (1 - 1.0 / tc_e) + x.unsqueeze(2) * post.unsqueeze(1)
        w = w + (rates[0] * given * trace).sum(0)
        assert torch.allclose(conn.pipeline[0].value, w, rtol=1e-6, atol=2e-7)
    assert (w - start).abs().max() > 1e-3


@pytest.fixture(params=["small", "large", "large, one thread"])
def size(request, monkeypatch):
    """Which way a dense step takes on a CPU: the one for large matrices or the other."""
    n = torch.get_num_threads()
    torch.set_num_threads(1 if "one" in request.param else 2)
    least = float("inf") if request.param == "small" else 0
    rule = MCC_learning.MCC_LearningRule
    monkeypatch.setattr(rule, "_large_from", least, raising=False)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize("rates", ["numbers", "per weight"])
@pytest.mark.parametrize(
    "limits", ["numbers", "whole numbers", "per weight", "per target", "double"]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_mcc_weight_dependent_step_is_the_plain_formula(dtype, limits, rates, size):
    """``MCC_learning.WeightDependentPostPre`` writes the three matrices of a large dense
    connection into memory that it keeps. Here against the formula it had before, with new
    matrices: the same bits, for one sample and for several, in turns.

    Caught: one memory for both terms; the difference to a limit in double precision
    rounded to the type of the weights; the sign of the term that raises a weight.
    """
    g = torch.Generator().manual_seed(4)
    n_in, n_out = 30, 20
    low, high = {
        "numbers": (0.1, 0.7),
        "whole numbers": (0, 1),
        "per weight": [
            torch.rand(n_in, n_out, generator=g) * 0.1 + x for x in (0, 0.8)
        ],
        "per target": [torch.rand(n_out, generator=g) * 0.1 + x for x in (0, 0.8)],
        "double": [
            torch.rand(n_in, n_out, generator=g, dtype=torch.float64) * 0.1 + x
            for x in (0, 0.8)
        ],
    }[limits]
    nu = [0.03, 0.05]
    if rates == "per weight":
        nu = [torch.rand(n_in, n_out, generator=g) * n for n in nu]
    source, target = Input(n=n_in, traces=True), LIFNodes(n=n_out, traces=True)
    w = (torch.rand(n_in, n_out, generator=g) * 0.4 + 0.2).to(dtype)
    rule = dict(learning_rule=MCC_learning.WeightDependentPostPre, nu=nu)
    weight = Weight("w", w.clone(), range=[low, high], value_dtype=dtype, **rule)
    conn = MulticompartmentConnection(source, target, "cpu", [weight])
    low, high = weight.range
    start = w
    for batch in (1, 1, 4, 4, 1, 3):
        s_pre, x_pre = torch.rand(2, batch, n_in, generator=g)
        s_post, x_post = torch.rand(2, batch, n_out, generator=g)
        source.s, target.s, source.x, target.x = (
            s_pre < 0.3,
            s_post < 0.3,
            x_pre,
            x_post,
        )
        conn.update(learning=True)

        s_pre, s_post = source.s.float(), target.s.float()
        down, up = s_pre.t() @ x_post, x_pre.t() @ s_post
        if rates == "numbers":
            down, up = down * torch.tensor(nu[0]), up * torch.tensor(nu[1])
        else:
            down, up = down * nu[0], up * nu[1]
        down, up = down * (w - low), up * (high - w)
        w = w.clone().add_(up - down)
        w = w.clamp_(low, high) if limits.endswith("numbers") else w
        if not limits.endswith("numbers"):
            w = w.clamp_(*(torch.as_tensor(x, dtype=dtype) for x in (low, high)))
        assert torch.equal(weight.value, w)
    assert (w - start).abs().max() > 0.05


@pytest.mark.parametrize("mu", [1.0, 0.5, 2.0, 0.0])
@pytest.mark.parametrize("rates", ["number", "per weight"])
@pytest.mark.parametrize(
    "limit", ["number", "whole number", "per weight", "per target", "double"]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_mcc_diehl_and_cook_step_is_the_plain_formula(dtype, limit, rates, mu, size):
    """``MCC_learning.DiehlAndCook`` leaves out the weights of target neurons that did not
    spike, or writes its matrices into memory that it keeps. Here against the formula it
    had before: the same bits, for no, one, a few and many spikes, for one sample and for
    several, in turns.

    Caught: the limits or the rates of other target neurons; the sign of the room below the
    limit; that room not cut at 0; the difference to a limit in double precision rounded to
    the type of the weights.
    """
    g = torch.Generator().manual_seed(4)
    n_in, n_out, x_tar = 30, 40, 0.2
    high = {
        "number": 0.7,
        "whole number": 1,
        "per weight": torch.rand(n_in, n_out, generator=g) * 0.1 + 0.8,
        "per target": torch.rand(n_out, generator=g) * 0.1 + 0.8,
        "double": torch.rand(n_in, n_out, generator=g, dtype=torch.float64) * 0.1 + 0.8,
    }[limit]
    nu = 0.05 if rates == "number" else torch.rand(n_in, n_out, generator=g) * 0.05
    source, target = Input(n=n_in, traces=True), LIFNodes(n=n_out)
    w = (torch.rand(n_in, n_out, generator=g) * 0.4 + 0.2).to(dtype)
    rule = dict(learning_rule=MCC_learning.DiehlAndCook, nu=[0.0, nu])
    weight = Weight("w", w.clone(), range=[0 * high, high], value_dtype=dtype, **rule)
    conn = MulticompartmentConnection(source, target, "cpu", [weight])
    # A weight above its limit, as it is before the clamp of the first step.
    weight.value[:, ::3] += 0.5
    w = weight.value.clone()
    weight.learning_rule.x_tar, weight.learning_rule.mu = x_tar, mu
    low, high = weight.range
    start = w
    for batch, spikes in (
        *((1, 0), (1, 1), (1, 3), (1, 40), (1, 4), (1, 5), (1, 20)),
        *((4, 0), (4, 1), (4, 10), (1, 2), (3, 40)),
    ):
        x_pre = torch.rand(batch, n_in, generator=g)
        order = torch.rand(batch, n_out, generator=g).argsort(1)
        source.x, target.s = x_pre, order < spikes
        source.s = torch.zeros(batch, n_in, dtype=torch.bool)
        conn.update(learning=True)

        corr = (x_pre - x_tar).t() @ target.s.float()
        factor = high - w
        if mu != 1.0:
            factor = factor.clamp(min=0.0) ** mu
        eta = weight.learning_rule.nu[1]
        w = w.clone().add_(eta * corr * factor).clamp_(low, high)
        assert torch.equal(weight.value, w), (batch, spikes)
    assert (w - start).abs().max() > 1e-3


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [5, -65.0, 0.1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("n", [7, 9216, 20001])
def test_fill_is_masked_fill(n, dtype, value, device):
    """``nodes._fill`` sets the reset voltage, the refractory counter and the trace with
    ``torch.where`` on a GPU and for many neurons. Same bits as ``masked_fill_``, in place.

    Caught: the value and the old numbers exchanged; the result left out of place.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, n, generator=g).to(device, dtype)
    x[0, :4] = torch.tensor([float("nan"), -0.0, float("inf"), -float("inf")])
    where = (torch.rand(3, n, generator=g) < 0.1).to(device)
    where[0, :4] = False
    value, want = torch.tensor(value, device=device), x.clone()
    want.masked_fill_(where, value)
    place, whole = x.data_ptr(), {2: torch.int16, 4: torch.int32, 8: torch.int64}
    nodes._fill(x, where, value)
    assert x.data_ptr() == place and x.dtype == dtype
    whole = whole[x.element_size()]
    assert torch.equal(x.view(whole), want.view(whole))


def test_fill_lets_gradients_through():
    """Caught: ``torch.where(out=...)`` without the question for a gradient."""
    x = torch.ones(1, 10000, requires_grad=True)
    y = x * 2
    where = torch.arange(10000)[None] < 10
    nodes._fill(y, where, torch.tensor(3.0))
    y.sum().backward()
    assert torch.equal(x.grad, 2.0 * ~where)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize(
    "size, kernel, geometry",
    [
        ((2, 30), 4, dict(stride=3)),
        ((3, 17), 5, dict(padding=2, dilation=2)),
        ((1, 6, 7, 8), 3, dict()),
        ((2, 6, 7, 8), (3, 2, 1), dict(stride=(1, 2, 2), padding=(1, 0, 2))),
        ((2, 7, 7, 7), 2, dict(dilation=(1, 2, 3), padding=1)),
        # Here ``_unfold`` gives a view with gaps in memory, or one that overlaps.
        ((1, 37), 1, dict(stride=2)),
        ((2, 37), 1, dict(stride=2)),
        ((1, 37), 1, dict(stride=3, dilation=2)),
        ((1, 30), 4, dict(stride=1)),
        ((1, 9, 5, 4), (3, 1, 1), dict(stride=(5, 1, 1), dilation=(3, 1, 1))),
        ((1, 7, 7, 7), 1, dict(stride=2)),
    ],
)
def test_convolution_reads_by_index_what_unfold_reads(
    size, kernel, geometry, batch, device, monkeypatch
):
    """``Conv._columns`` in 1D and 3D: the same numbers in the same places in memory, so a
    product with them has the same bits; and the choice between the two forms.

    Caught: the channels left out of the places; the places of the input before padding;
    the index for a large result with several threads; the index where ``_unfold`` gives a
    view (a learned weight then changed in its last digits).
    """
    n = len(size) - 1
    out = torch.nn.functional
    out = {1: out.conv1d, 3: out.conv3d}[n](
        torch.zeros(1, *size),
        torch.zeros(
            4, size[0], *((kernel,) * n if isinstance(kernel, int) else kernel)
        ),
        **geometry,
    )
    cls = {1: MCC_Conv1dConnection, 3: MCC_Conv3dConnection}[n]
    layers = Input(shape=size), LIFNodes(shape=tuple(out.shape[1:]))
    shape = cls(*layers, kernel_size=kernel, **geometry).topology
    g = torch.Generator().manual_seed(0)
    x = torch.rand(batch, *size, generator=g).to(device)
    choose, by_index = Conv._by_index, {}
    for yes in (False, True):
        monkeypatch.setattr(Conv, "_by_index", staticmethod(lambda x, n, yes=yes: yes))
        by_index[yes] = shape._columns(x)
    assert torch.equal(by_index[True], by_index[False])
    assert by_index[True].stride() == by_index[False].stride()
    _, positions, reads = by_index[False].shape
    packed = by_index[False].stride() == (positions * reads, reads, 1)
    assert (shape._reads[1] is not None) == packed
    assert packed == (size not in ((1, 37), (2, 37), (1, 30), (1, 9, 5, 4)))
    assert "_reads" not in vars(pickle.loads(pickle.dumps(shape)))

    if device == "cuda":
        assert choose(x, 2**30)
        return
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        assert choose(x, 2**17 - 1) and not choose(x, 2**17)
        torch.set_num_threads(1)
        assert choose(x, 2**30)
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def conv_1d():
    """A 1D convolution that reads by index: 2 channels of 9 numbers, 3 filters."""
    layers = Input(shape=(2, 9)), LIFNodes(shape=(3, 7))
    return MCC_Conv1dConnection(*layers, kernel_size=3)


def _corr_by_unfold(shape, x, post):
    n = len(shape.kernel_size)
    x = F.pad(x, [p for p in reversed(shape.padding) for _ in range(2)])
    assert n != 2
    out = torch.bmm(post.flatten(2), shape._unfold(x))
    return out.view(-1, *shape.param_shape)


@pytest.mark.parametrize("device", DEVICES)
def test_the_index_of_a_convolution_follows_its_geometry(conv_1d, device):
    """After a first use: another device, another dilation and padding, another source with
    as many neurons, an input of a wrong size, and tensors without content.

    Caught: the index kept whatever the device, the shape of the input or the geometry is.
    """
    shape, g = conv_1d.topology, torch.Generator().manual_seed(0)
    x = torch.rand(2, 2, 9, generator=g).to(device)
    post = torch.rand(2, 3, 7, generator=g).to(device)

    def right():
        return torch.equal(shape.corr(x, post), _corr_by_unfold(shape, x, post))

    assert right() and shape._reads[1] is not None
    with pytest.raises(RuntimeError, match="batch2 tensor to be"):
        shape.corr(torch.rand(2, 2, 12, device=device), post)
    assert right()
    for other in ("cpu", device):
        x, post = x.to(other), post.to(other)
        assert right()
    shape.dilation, whole, post = (2,), post, post[..., :5]
    assert right()  # with an input of the same size as before
    post = whole
    shape.dilation, shape.padding = (2,), (1,)
    assert right()
    shape.dilation, shape.padding = (1,), (0,)
    x = x.reshape(2, 3, 6)
    shape.bind(Input(shape=(3, 6)), LIFNodes(shape=(3, 4)))
    post = post[..., :4]
    assert right()
    conv_1d.to_empty(device=device)
    assert right()


@pytest.mark.parametrize("device", DEVICES)
def test_columns_that_are_the_input_itself_stay_so(device):
    """One channel and a kernel of 1 need no copy, and the product may round by where the
    input lies in memory (seen on a CPU for inputs that do not start at a multiple of 64
    bytes), so a copy by index is another result.

    Caught: only the steps in memory compared, not whether there was a copy.
    """
    layers = Input(shape=(1, 37)), LIFNodes(shape=(25, 37))
    shape = MCC_Conv1dConnection(*layers, kernel_size=1).topology
    x = torch.rand(38, device=device)[1:].view(1, 1, 37)
    for _ in range(3):
        assert shape._columns(x).data_ptr() == x.data_ptr()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["conv", "local"])
def test_a_gradient_takes_the_way_of_before(kind, conv_1d, device):
    """The gradient of ``index_select`` adds in another order, which on a GPU also changes
    from call to call, so an input with a gradient does not take it.

    Caught: ``index_select`` for every input, in each of the two shapes.
    """
    g = torch.Generator().manual_seed(0)
    if kind == "conv":
        shape = conv_1d.topology
        x, post = torch.rand(2, 2, 9, generator=g), torch.rand(2, 3, 7, generator=g)
        x, post = x.to(device).requires_grad_(), post.to(device)
        shape.corr(x.detach(), post)
        out = shape._columns(x)
    else:
        size, target = (1, 12, 12, 12), LIFNodes(n=2 * 5**3)
        shape = Local((4, 4, 4), (2, 2, 2), 2)
        shape.bind(Input(shape=size), target)
        x = torch.rand(8, *size, generator=g).to(device).requires_grad_()
        out = shape._windows(x)
    names, todo = set(), [out.grad_fn]
    while todo:
        fn = todo.pop()
        names.add(type(fn).__name__)
        todo += [f for f, _ in fn.next_functions if f is not None]
    assert not any(name.startswith("IndexSelect") for name in names), names


@pytest.mark.parametrize("device", DEVICES)
def test_fill_allows_and_refuses_what_masked_fill_does(device):
    """Forward gradients, ``vmap``, whole numbers, a plain number and one value for each
    neuron work, and a value too large for the type raises, for every size on every
    device.

    Caught: ``torch.where`` without the question for a tensor or for the types, or without
    the way back to ``masked_fill_``.
    """
    for n in (10, 10000):
        x = torch.rand(2, n, device=device)
        where, five = x > 0.5, torch.tensor(5.0, device=device)
        want = x.masked_fill(where, 5.0)

        def filled(x):
            x = x.clone()
            nodes._fill(x, where[0], five)
            return x

        want = x.masked_fill(where[0], 5.0)
        assert torch.equal(torch.func.vmap(filled)(x), want)
        value, slope = torch.func.jvp(filled, (x,), (torch.ones_like(x),))
        assert torch.equal(value, want)
        assert torch.equal(slope, (~where[0]).float().expand(2, n))
        whole = torch.zeros(2, n, dtype=torch.int32, device=device)
        nodes._fill(whole, where, torch.tensor(5, device=device))
        assert torch.equal(whole, 5 * where.int())
        plain = x.clone()
        nodes._fill(plain, where, 5.0)
        assert torch.equal(plain, x.masked_fill(where, 5.0))
        for y, big in ((x.half(), 10**5), (x.clone(), 1e300)):
            dtype = torch.int64 if isinstance(big, int) else torch.float64
            with pytest.raises(RuntimeError, match="without overflow"):
                nodes._fill(y, where, torch.tensor(big, dtype=dtype, device=device))
        each = torch.arange(n, device=device).float()
        for value in (each, each[-1:]):
            got = x.clone()
            nodes._fill(got, where, value)
            assert torch.equal(got, torch.where(where, value, x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "case",
    ["plain", "double", "sparse", "compressed", "turned", "wrong size", "number"],
)
def test_the_input_of_a_layer_is_zeros_plus_every_output(case, device):
    """On a GPU ``Network._get_inputs`` takes the first output plus zero, where it added
    that output to a tensor of zeros. The same bits, type and layout, and a tensor of its
    own, whatever a connection returns.

    Caught: the first output itself (its -0.0, and the memory of the connection); no
    question for the type, the shape or the layout.
    """
    net, g = Network(dt=1.0, batch_size=3), torch.Generator().manual_seed(0)
    net.add_layer(Input(shape=(4, 5)), "in")
    net.add_layer(LIFNodes(shape=(6, 7)), "out")
    net.to(device)
    outs = [torch.rand(3, 6, 7, generator=g).to(device) - 0.5 for _ in range(2)]
    outs[0][0, 0, :3] = torch.tensor([-0.0, float("nan"), float("inf")])
    outs[0] = {
        "plain": lambda x: x,
        "double": lambda x: x.double() / 3,
        "sparse": lambda x: x.to_sparse(),
        "compressed": lambda x: (x + 1).to_sparse_csr(),
        "turned": lambda x: x.transpose(1, 2).contiguous().transpose(1, 2),
        "wrong size": lambda x: x[:1],
        "number": lambda x: 0.5,
    }[case](outs[0])
    for used in (1, 2):
        net.connections = {
            ("in" if i == 0 else f"in{i}", "out"): SimpleNamespace(
                source=net.layers["in"],
                target=net.layers["out"],
                compute=lambda s, i=i: outs[i],
            )
            for i in range(used)
        }
        want = torch.zeros(3, 6, 7, device=device)
        for out in outs[:used]:
            want += out
        got = net._get_inputs()["out"]
        assert got.dtype == want.dtype and got.stride() == want.stride()
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
        assert all(got is not out for out in outs)
        if case != "number":
            before = outs[0].to_dense().clone()
            got.zero_()
            assert torch.equal(outs[0].to_dense().nan_to_num(), before.nan_to_num())


def test_stored_places_follow_the_value():
    """``stored`` of a sparse weight is kept between calls. It is that of the value also
    after an assignment, a copy into the value, a load, a copy of the network and a move.

    Caught: kept as long as the number of stored weights is the same; kept for ever; the
    index matrix not held, so that another one can take its address.
    """

    def right(f):
        want = f.value._indices()[1:]
        return all(torch.equal(a, b) for a, b in zip(f.stored, want, strict=True))

    def matrix(seed):
        # The same number of stored weights each time, in other places.
        g = torch.Generator().manual_seed(seed)
        w = torch.zeros(300)
        w[torch.randperm(300, generator=g)[:40]] = 0.5
        return w.view(20, 15)

    def build(seed):
        net = Network(dt=1.0)
        net.add_layer(Input(n=20, traces=True), "in")
        net.add_layer(LIFNodes(n=15, traces=True), "out")
        rule = dict(learning_rule=MCC_learning.PostPre, nu=(1e-2, 1e-2))
        f = Weight("w", matrix(seed), sparse=True, range=[0.0, 1.0], **rule)
        layers = net.layers["in"], net.layers["out"]
        net.add_connection(MulticompartmentConnection(*layers, "cpu", [f]), "in", "out")
        return net, f

    net, f = build(0)
    assert right(f) and f.stored is f.stored
    others = [matrix(seed)[None].to_sparse() for seed in range(1, 30)]
    for other in others:  # memory that is given back is soon used again
        f.value = None
        f.value = other.clone()
        assert right(f)
    f.value.copy_(matrix(30)[None].to_sparse())
    assert right(f)
    other, g = build(31)
    assert right(g)
    other.load_state_dict(net.state_dict())
    assert right(g) and torch.equal(g.value.to_dense(), f.value.to_dense())
    twin = pickle.loads(pickle.dumps(net)).connections["in", "out"].pipeline[0]
    assert twin._places is None and right(twin)
    # Two index matrices with one start in memory and as many entries.
    rows, size = torch.arange(80).view(2, 40).remainder(15), (1, 20, 15)
    rows = torch.stack([torch.zeros_like(rows[0]), *rows])
    for part in (rows[:, :20], rows[:, ::2]):
        f.value = torch.sparse_coo_tensor(part, torch.ones(20), size)
        assert f.value._indices().data_ptr() == rows.data_ptr() and right(f)
    if torch.cuda.is_available():
        net.to("cuda")
        assert right(f) and f.stored[0].is_cuda
        # Without entries both index matrices lie at the address 0.
        empty = torch.zeros(1, 20, 15).to_sparse()
        for device in ("cpu", "cuda"):
            f.value = empty.to(device)
            assert f.stored[0].device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rates", ["numbers", "per weight"])
@pytest.mark.parametrize("batch", [1, 16])
def test_btsp_step_is_the_plain_formula(batch, rates, device):
    """The step of ``MCC_learning.BTSP`` adds both parts of the growth to the weights in
    place, looks for plateaus first, and does nothing to the weights before there is one.
    Here against the plain formula: one outer product per sample at every step, their sum,
    and one scaling.

    Caught: the two rates exchanged; a pair in the same step counted on both sides; the
    growth averaged over the samples.
    """
    g = torch.Generator().manual_seed(8)
    net = Network(dt=1.0, batch_size=batch)
    for name, n in (("in", 40), ("out", 25), ("plateau", 25)):
        net.add_layer(Input(n=n), name)
    layers = [net.layers[name] for name in ("in", "out", "plateau")]
    w = torch.rand(40, 25, generator=g)
    nu = [torch.tensor(0.2), torch.tensor(0.1)]
    if rates == "per weight":
        nu = [0.2 * torch.rand(40, 25, generator=g) for _ in range(2)]
    rule = dict(learning_rule=MCC_learning.BTSP, nu=nu, signal=layers[2])
    constants = dict(gain_after=1.3, tc_pre=50.0, tc_plateau=30.0)
    feature = Weight("w", w.clone(), **rule, **constants)
    conn = MulticompartmentConnection(*layers[:2], "cpu", [feature])
    net.add_connection(conn, "in", "out")
    net.to(device)
    start = w = w.to(device)
    nu = [n.to(device) for n in nu]
    p_pre = torch.zeros(batch, 40, device=device)
    p_plateau = torch.zeros(batch, 25, device=device)
    for t in range(60):
        s = (torch.rand(batch, 40, generator=g) < 0.1).float().to(device)
        plateau = (torch.rand(batch, 25, generator=g) < 0.03 * (t % 2)).float()
        plateau = plateau.to(device)
        conn.source.s, layers[2].s = s, plateau
        conn.update(learning=True)

        p_pre = p_pre * math.exp(-1 / 50.0) + s
        p_plateau = p_plateau * math.exp(-1 / 30.0)
        before = torch.bmm(p_pre.unsqueeze(2), plateau.unsqueeze(1)).sum(0)
        after = torch.bmm(s.unsqueeze(2), 1.3 * p_plateau.unsqueeze(1)).sum(0)
        p_plateau = p_plateau + plateau
        w = w + nu[1] * before + nu[0] * after
        w = w * (start.sum(0) / w.sum(0))
        torch.testing.assert_close(feature.value.data, w, rtol=3e-6, atol=1e-7)
    assert (w - start).abs().max() > 0.1


@pytest.mark.parametrize("adds", [True, False], ids=["all", "nearest"])
@pytest.mark.parametrize("nu", [(0.05, 0.02), (-0.02, 0.05), (0.0, 0.05), (0.05, 0.0)])
@pytest.mark.parametrize("shape", ["dense", "double", "sparse", "conv", "local"])
@pytest.mark.parametrize("device", DEVICES)
def test_mcc_triplet_step_is_the_plain_formula(device, shape, nu, adds):
    """``MCC_learning.TripletSTDP`` puts its two terms next to each other as two halves of
    one batch, and the learning rates into the amplitudes. Here against the formula it had
    before, one term after the other, for one sample and for several, in turns. The sum is
    rounded in another order, so 1e-6 is allowed.

    Caught: the halves of one side swapped; one rate for both terms; the slow trace read
    without its decay, or after the spike; the sign of a negative rate; the change of all
    pairs added to a sparse weight.
    """
    g = torch.Generator().manual_seed(8)
    topology, sides = {
        "conv": (lambda: Conv(2), ([2, 6], [3, 5])),
        "local": (
            lambda: Local(kernel_size=2, stride=2, n_filters=2),
            ([2, 6], [2, 3]),
        ),
    }.get(shape, (Dense, ([12], [9])))
    layers = [Input(shape=n, traces=True, traces_additive=adds) for n in sides]
    a2, a3, tcs = (0.4, 0.7), (0.9, 0.3), (60.0, 25.0)
    names = ("a2_minus", "a2_plus", "a3_minus", "a3_plus", "tc_x", "tc_y")
    # So small that not every weight ends at a limit; more synapses share one in the second.
    nu = [n / (20 if shape in ("conv", "local") else 5) for n in nu]
    options = dict(zip(names, (*a2, *a3, *tcs)), nu=nu)
    dtype = torch.float64 if shape == "double" else torch.float32
    topology = topology()
    topology.bind(*layers)
    w = 0.3 + 0.4 * torch.rand(topology.param_shape, generator=g, dtype=dtype)
    rule = dict(learning_rule=MCC_learning.TripletSTDP, value_dtype=dtype, **options)
    stored = (torch.rand(w.shape, generator=g) < 0.5) | (shape != "sparse")
    w = w * stored
    low = 0.0 if shape == "sparse" else 0.2  # a pair without a synapse has weight 0
    given = w.to_sparse() if shape == "sparse" else w.clone()
    rule["sparse"] = shape == "sparse"
    weight = Weight("w", given, range=[low, 0.8], **rule)
    conn = MulticompartmentConnection(*layers, "cpu", [weight], topology=topology)
    conn.dt = 1.0
    conn.to(device)
    w = start = w.to(device)
    stored = stored.to(device)
    for batch in (1, 3, 1):
        slow = [torch.zeros(batch, layer.n, device=device) for layer in layers]
        for _ in range(12):
            for layer in layers:
                s = torch.rand(batch, *layer.shape, generator=g) < 0.3
                x = torch.rand(batch, *layer.shape, generator=g)
                layer.s, layer.x = s.to(device), x.to(device)
            conn.update(learning=True)

            s = [layer.s.flatten(1).float() for layer in layers]
            x = [layer.x.flatten(1) for layer in layers]
            change = []
            for i in (0, 1):
                slow[i] = slow[i] * math.exp(-1.0 / tcs[i])
                change.append(s[i] * (a2[i] + a3[i] * slow[i]))
                slow[i] = slow[i] + s[i] if adds else slow[i].masked_fill(s[i] != 0, 1)
            forms = [layer.shape for layer in layers]
            pre = [topology.layout(v.view(batch, *forms[0])) for v in (change[0], x[0])]
            post = [
                topology.layout(v.view(batch, *forms[1])) for v in (x[1], change[1])
            ]
            down, up = (topology.corr(a, b).sum(0) for a, b in zip(pre, post))
            w = (w - nu[0] * down + nu[1] * up).clamp(low, 0.8) * stored
            got = weight.value.to_dense() if shape == "sparse" else weight.value
            got = got.view_as(w)
            torch.testing.assert_close(got, w, rtol=0, atol=1e-6)
    assert ((w > low) & (w < 0.8) & ((w - start).abs() > 0.02)).any()
