import inspect
import math
import warnings
import weakref
from abc import ABC, abstractmethod
from numbers import Integral, Number
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .._deprecation import REMOVED, announce
from ..network.nodes import Nodes, SRM0Nodes
from ..network.shapes.base import (
    DEFAULT_REDUCTIONS,
    _read_tensor,
    change_count,
    one_per_sample,
    reduce_batch,
    spread,
    unchanged,
)
from ..network.shapes.dense import Dense
from ..network.topology import (
    AbstractMulticompartmentConnection,
    MulticompartmentConnection,
)
from ..network.topology_features import AbstractFeature, read_polarity


def multicompartment_rule(rule: Optional[type]) -> type:
    # language=rst
    """
    The rule class a feature uses when it is given ``rule``: any subclass of
    ``MCC_LearningRule`` as it is, ``NoOp`` for :code:`None`, and for a rule of
    ``bindsnet.learning`` its version in this module.

    :param rule: The class given as ``learning_rule`` or ``update_rule``.
    """
    from . import learning

    if rule is None:
        return NoOp
    if inspect.isclass(rule) and issubclass(rule, MCC_LearningRule):
        return rule
    name = getattr(rule, "__name__", repr(rule))
    twin = globals().get(name) if getattr(learning, name, None) is rule else None
    if twin is None:
        raise TypeError(
            f"{name} is not a multicompartment learning rule: a rule of your own must "
            "be a subclass of bindsnet.learning.MCC_learning.MCC_LearningRule"
        )
    announce(
        f"bindsnet.learning.{name} is the rule of the old connection classes, and will "
        f"be removed with them in BindsNET {REMOVED}. Its multicompartment version, "
        f"bindsnet.learning.MCC_learning.{name}, is used here; pass that class instead."
    )
    return twin


def _unread_options(rule: type, options: Iterable[str]) -> list:
    # language=rst
    """
    The names in ``options`` that ``rule`` does not take. A class of your own that takes
    any name (``**kwargs``) may read them all. ``NoOp`` takes what any rule here takes: a
    connection may be given its options before its rule.
    """
    if rule is NoOp:
        rules = [
            r for r in MCC_LearningRule.__subclasses__() if r.__module__ == __name__
        ]
        unread = [_unread_options(r, options) for r in rules if r is not NoOp]
        return sorted(set(options).intersection(*unread))
    known = set()
    for cls in rule.__mro__:
        if issubclass(cls, MCC_LearningRule) and "__init__" in vars(cls):
            parameters = inspect.signature(cls.__init__).parameters.values()
            if cls.__module__ != __name__:
                if any(p.kind is p.VAR_KEYWORD for p in parameters):
                    return []
            known.update(p.name for p in parameters)
    return sorted(set(options) - known)


def _kept_fraction(decay: float, feature) -> float:
    # What a step of ``decay`` leaves of each value, 1 for none.
    if not decay:
        return 1.0
    value = None if feature is None else feature.entries
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        if decay < torch.finfo(value.dtype).eps / 4:
            warnings.warn(
                f"decay {decay:g} does nothing to values of {value.dtype}: the change of "
                "each step is rounded away"
            )
    return 1.0 - decay


def _read_constant(name: str, value, zero: bool = False) -> torch.Tensor:
    # A time constant as a tensor. ``zero``: 0 has a meaning too.
    try:
        tc = torch.as_tensor(value).detach().clone()
    except (TypeError, ValueError, RuntimeError) as e:
        raise TypeError(f"{name} takes a time constant, not {value!r:.60}") from e
    if not ((tc >= 0) if zero else (tc > 0)).all():
        least = "of 0 or more" if zero else "above 0"
        raise ValueError(f"{name} takes a time constant {least}, not {value!r:.60}")
    return tc


def _read_average(average_update) -> int:
    if not isinstance(average_update, Integral) or average_update < 0:
        raise ValueError(
            "average_update takes the number of updates to average over, 0 for no "
            f"averaging, not {average_update!r:.60}"
        )
    return average_update


class _BareValue:
    # The value of a rule that was built by hand, without a feature. It answers a rule
    # as a feature does.
    entries = AbstractFeature.entries
    stored = AbstractFeature.stored
    bounds = AbstractFeature.bounds
    _make_bounds = AbstractFeature._make_bounds
    _check_limits = AbstractFeature._check_limits
    fix_signs = AbstractFeature.fix_signs
    positive = _bounds = _limits_seen = None
    name = "value"

    def __init__(self, value, range) -> None:
        self.value, self.range = value, range


class MCC_LearningRule(ABC):
    # language=rst
    """
    Abstract base class for the learning rules of a ``MulticompartmentConnection``.

    A rule of your own defines :meth:`update` and works on every connection shape. It
    reads the layers through ``self.connection.pre(name)`` and ``post(name)``, gives a
    pair of them to :meth:`add`, and ends with ``super().update(**kwargs)``, which
    applies the decay and the bounds::

        class PreOnly(MCC_LearningRule):
            def update(self, **kwargs):
                c = self.connection
                self.add(c.pre("s"), c.post("x"), self.nu[0], -1.0)
                super().update(**kwargs)

    Tensors that a rule carries from step to step are named in :attr:`state`; they are
    then cleared by a reset, moved with the connection and saved in the ``state_dict``.
    """

    # Names of the attributes carried between steps (tensors, counters, or None).
    state: Tuple[str, ...] = ()

    # Averaging, see PostPre, MSTDP and MSTDPET. 0: every update is applied at once.
    average_update = 0
    continues_update = False

    # The layer that the rule reads at every step, and which of its variables.
    _signal: Optional[Nodes] = None
    signal_var = "s"
    # Whether the rule learns from a reward, or from a signal in its place.
    _takes_reward = False
    # Whether the rule reads a signal for something else than a reward.
    _reads_signal = False
    # Whether the reward multiplies a trace with one number per weight.
    _keeps_eligibility = False

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Optional[torch.Tensor] = None,
        range: Optional[Union[list, tuple]] = None,
        nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        enforce_polarity: Union[bool, torch.Tensor] = False,
        feature: Optional[AbstractFeature] = None,
        signal: Optional[Nodes] = None,
        signal_var: str = "s",
        **kwargs,
    ) -> None:
        # language=rst
        """
        Abstract constructor for the ``MCC_LearningRule`` object. A feature builds its
        rule itself, from the options it was given.

        :param connection: A ``MulticompartmentConnection``.
        :param feature_value: Tensor to be updated, for a rule built without a feature.
        :param range: Allowed range for :code:`feature_value`, likewise.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events. Each
            of the two is a number or a tensor of rates in the form of the weights, with
            1 for a dimension that shares its rates: on a dense connection ``[source,
            target]``, ``[source, 1]`` or ``[1, target]``. A tensor is copied. See
            :meth:`scale_learning_rates` to change the rates later.
        :param reduction: Method for reducing parameter updates along the batch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        :param enforce_polarity: Keeps every source neuron excitatory or inhibitory
            (Dale's principle). The sign is that of the sum of the neuron's starting
            weights; a sum of 0 counts as excitatory. Starting weights of the other sign
            become 0, and no weight crosses 0 while learning. On a convolution the sign
            is per input channel.
        :param feature: The feature whose value the rule changes. It owns the value, its
            range and its sign.
        :param signal: A layer that takes the place of the reward, with one neuron, or
            with one per target neuron. The rule reads it at every step, after all layers
            have made that step. Add it to the network as well. For ``MSTDP``,
            ``MSTDPET``, ``Rmax`` and rules of your own, see :meth:`read_signal`. In
            ``PostPre`` it sets how strongly a source spike weakens a synapse,
            and from it ``BTSP`` takes its plateaus.
        :param signal_var: The variable of ``signal`` to read: ``"s"``, its spikes, or the
            numbers that an ``Input`` layer is given; ``"x"``, its trace; or ``"v"``, its
            voltage.
        """
        self._refuse_old_name()
        if not isinstance(connection, MulticompartmentConnection):
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )
        # Connection parameters.
        self.connection = connection
        self.source = connection.source
        self.target = connection.target
        if feature is None:
            range = self._default_range if range is None else range
            feature = _BareValue(feature_value, range)
            polarity = read_polarity(enforce_polarity)
            if polarity is not False:
                feature.fix_signs(connection.topology, polarity)
        self.feature = feature

        # Learning rate(s).
        if nu is None and self._default_nu is None:
            raise ValueError(f"{type(self).__name__} needs a learning rate: give it nu")
        self.nu = self._default_nu if nu is None else nu

        if not self.nu.any() and not isinstance(self, NoOp):
            warnings.warn(
                f"nu is set to [0., 0.] for {type(self).__name__} learning rule. "
                + "It will disable the learning process."
            )

        # Parameter update reduction across minibatch dimension.
        if reduction is None:
            if self.source.batch_size == 1:
                self.reduction = torch.squeeze
            else:
                self.reduction = torch.sum
        else:
            self.reduction = reduction

        # Weight decay.
        self.decay = _kept_fraction(decay, self.feature)

        if signal is not None:
            self.signal_var = signal_var
            self.signal = signal
        elif signal_var != "s":
            raise ValueError(f"signal_var={signal_var!r} without a signal to read")

    @property
    def signal(self) -> Optional[Nodes]:
        # language=rst
        """
        The layer that the rule reads in place of the reward, or None. Another layer can be
        assigned at any time. It is read by ``signal_var``: set that first.
        """
        return self._signal

    @signal.setter
    def signal(self, signal: Optional[Nodes]) -> None:
        if signal is None:
            self._signal = None
            return
        rule, n, var = type(self).__name__, self.target.n, self.signal_var
        reads = self._takes_reward or self._reads_signal
        if type(self).update.__module__ == __name__ and not reads:
            raise TypeError(f"{rule} does not read a signal")
        if not isinstance(signal, Nodes):
            raise TypeError(f"signal takes a layer, not {signal!r:.60}")
        if signal.n not in (1, n):
            raise ValueError(
                f"signal takes a layer of 1 neuron or {n}, one per target neuron, not "
                f"{signal.n}"
            )
        now = getattr(signal, var, None)
        if not isinstance(now, torch.Tensor) or now.dim() == 0:
            hint = ": build it with traces=True" if var == "x" else ""
            raise ValueError(
                f"the signal layer, {type(signal).__name__}, has no variable {var!r}{hint}"
            )
        thresh = getattr(signal, "thresh", None)
        if (
            var == "s"
            and thresh is not None
            and torch.as_tensor(thresh).isposinf().all()
        ):
            raise ValueError(
                f"the signal layer, {type(signal).__name__}, never spikes, its threshold is "
                "infinite, and signal_var='s' reads its spikes: read its voltage with "
                "signal_var='v'"
            )
        shape = self.connection.topology
        if signal.n > 1 and self._keeps_eligibility and shape.target_form is None:
            raise ValueError(
                f"{rule} keeps one trace per weight, and on a {type(shape).__name__} "
                "connection target neurons may share a weight: give a signal layer of 1 "
                "neuron, or use MSTDP"
            )
        dims = shape.layout(torch.zeros(1, *self.target.shape)).dim()
        one = signal.n == 1
        self._check_use_of_signal()
        self._signal_form = -1, *([1] * (dims - 1) if one else self.target.shape)
        self._signal = signal

    def _check_use_of_signal(self) -> None:
        # Whether a layer would change anything, asked when the rule is given one.
        pass

    # Bounds of a rule that was built without a feature and without a range.
    _default_range = (-1, +1)
    # The learning rates when ``nu`` is left out. None: it has to be given.
    _default_nu = (0.2, 0.1)

    ### Learning rates ###

    # ``nu`` from before the first ``scale_learning_rates``; None if never scaled.
    _nu_given = None
    _nu_used = None  # see _on

    @property
    def nu(self) -> torch.Tensor:
        # language=rst
        """
        The learning rates for pre- and post-synaptic events: two numbers, kept on the CPU,
        where reading them costs no sync, or two sets of rates per weight, ``[2,
        *weights]``, on the device of the weights. Assigning takes what the constructor
        takes.
        """
        return self._nu

    @nu.setter
    def nu(self, nu) -> None:
        self._nu = self._read_rates(nu)

    def _read_rates(self, nu) -> torch.Tensor:
        nu = [nu, nu] if isinstance(nu, (float, int)) else nu
        pair = [_read_tensor("nu", n) for n in nu]
        if len(pair) != 2:
            raise ValueError(
                "nu takes one learning rate, or a pair for pre- and post-synaptic "
                f"events, not {len(pair)}"
            )
        numbers = (n.coalesce().values() if n.is_sparse else n for n in pair)
        if not all(n.isfinite().all() for n in numbers):
            raise ValueError("nu takes finite learning rates")
        if all(n.numel() == 1 for n in pair):
            return torch.tensor([float(n) for n in pair], dtype=torch.float)
        shape, device = self.connection.topology.param_shape, self.feature.value.device
        for n in pair:
            fits = len(n.shape) == len(shape) and all(
                a in (1, b) for a, b in zip(n.shape, shape)
            )
            if n.numel() != 1 and not fits:
                raise ValueError(
                    f"learning rates of shape {tuple(n.shape)} do not fit weights of "
                    f"shape {tuple(shape)}: give one per weight, with 1 for a dimension "
                    "that shares its rates"
                )
        sizes = zip(*(n.shape for n in pair if n.numel() > 1))
        too_many = self.connection.topology._large and all(max(s) > 1 for s in sizes)
        if too_many and self.feature.value.is_sparse:
            raise ValueError(
                f"feature {self.feature.name!r}: a learning rate for every pair of "
                f"{shape[0]} and {shape[1]} neurons is too much for a sparse weight. "
                "Give one per source neuron, [source, 1], or one per target neuron, "
                "[1, target]"
            )
        pair = [n.to_dense().to(device, torch.float) for n in pair]
        pair = [n.reshape([1] * len(shape)) if n.numel() == 1 else n for n in pair]
        return torch.stack(torch.broadcast_tensors(*pair))

    def learning_rate(self, i: int) -> torch.Tensor:
        # language=rst
        """
        Learning rate for pre- (``i = 0``) or post-synaptic events (``i = 1``), in a form
        that multiplies a change of ``self.feature.entries``: a number, or one per entry.
        """
        return self._per_entry(self._nu[i])

    def _per_entry(self, rate):
        # Rates per weight in the form of ``feature.entries``; a number as it is.
        stored = self.feature.stored
        if stored is None or not rate.dim():
            return rate
        return spread(rate, self.connection.topology.param_shape)[stored]

    def _on(self, i: int, rate) -> bool:
        # Whether ``rate``, which is ``nu[i]``, is other than 0 somewhere. For rates per
        # weight the answer is kept until they change: asking makes a GPU wait.
        if not rate.dim():
            return self._nu.tolist()[i] != 0  # no tensor operation
        nu, kept = self._nu, self._nu_used
        if kept is None or not unchanged(nu, *kept[:2]):
            kept = self._nu_used = nu, change_count(nu), nu.flatten(1).any(1).tolist()
        return kept[2][i]

    def scale_learning_rates(self, factor: Union[float, Sequence[float]]) -> None:
        # language=rst
        """
        Multiply the learning rates by ``factor``, from the next learning step on. Called
        again and again, for example with 0.99 after every sample, it lowers them step by
        step. This is a tool for training, not a model of what synapses do.

        ``reset_state_variables`` does not bring the first rates back. A ``state_dict``
        holds the rates once they were scaled, and a network that loads it goes on with
        them.

        :param factor: One number, or a pair for the pre- and the post-synaptic rate.
        """
        factor, nu = self._read_factor(factor), self._nu
        if self._nu_given is None:
            self._nu_given = nu
        self._nu = nu * factor.to(nu.device).view(2, *[1] * (nu.dim() - 1))

    def _read_factor(self, factor) -> torch.Tensor:
        # Two numbers. ``Network.scale_learning_rates`` asks all rules before it starts.
        factor = torch.as_tensor(factor, dtype=torch.float)
        if factor.shape not in ((), (1,), (2,)) or not factor.isfinite().all():
            raise ValueError(
                "scale_learning_rates takes one number, or a pair (pre, post), not "
                f"{factor.tolist()}"
            )
        return factor.expand(2)

    ### What a rule can use ###

    @property
    def feature_value(self) -> Optional[torch.Tensor]:
        # language=rst
        """
        The value the rule changes: that of its feature. Assigning copies in place.
        """
        return None if self.feature is None else self.feature.value

    @feature_value.setter
    def feature_value(self, value: torch.Tensor) -> None:
        if value is not self.feature.value:  # ``*=`` has already written in place
            self.feature.value.copy_(value)

    @property
    def min(self):
        # language=rst
        """
        Lower end of the feature's range.
        """
        return self.feature.range[0]

    @property
    def max(self):
        # language=rst
        """
        Upper end of the feature's range.
        """
        return self.feature.range[1]

    @property
    def dt(self) -> float:
        # language=rst
        """
        Simulation time step, which ``Network.add_connection`` gives the connection.
        """
        if self.connection.dt is None:
            raise RuntimeError(
                f"{type(self).__name__} needs the time step: add the connection to a "
                "Network, or set connection.dt"
            )
        return float(self.connection.dt)

    def read_signal(self) -> torch.Tensor:
        # language=rst
        """
        What the layer ``signal`` holds at this step, as ``float32``: one number per
        sample, or one per sample and target neuron, in the form that multiplies what
        ``self.connection.post`` gives. On a dense connection that is ``[batch, 1]`` or
        ``[batch, target.n]``. (An ``Updating`` feature runs a rule before the layers make
        their step: there it is what the layer held at the step before, as are the spikes.)
        """
        layer = self._signal
        if layer is None:
            raise RuntimeError(
                f"{type(self).__name__} reads a signal: give it a layer with signal=..."
            )
        if layer.dt is None:
            raise RuntimeError(
                f"{type(self).__name__} reads a layer that no network runs: add the "
                "signal layer to the network"
            )
        now, samples = getattr(layer, self.signal_var), len(self.target.s)
        if len(now) not in (1, samples) or now.numel() != len(now) * layer.n:
            raise ValueError(
                f"{self.signal_var!r} of the signal layer has shape {tuple(now.shape)}, "
                f"for {len(now)} samples of {layer.n} neurons; the batch has {samples}"
            )
        now = now.reshape(self._signal_form)
        return now.float() if layer.n == 1 else self.connection.topology.layout(now)

    def add(self, pre, post, rate, sign: float, slot: str = "") -> None:
        # language=rst
        """
        Add ``sign * rate * (pre correlated with post)`` to the value, reduced over the
        batch.

        :param pre: Source activity, from ``self.connection.pre``.
        :param post: Target activity, from ``self.connection.post``.
        :param rate: A learning rate from ``self.nu``: a number, or one per weight. (A
            factor per sample belongs on ``pre`` or ``post``.)
        :param slot: Names the averaging buffer, when a rule adds more than one term.
        """
        shape, f = self.connection.topology, self.feature
        if getattr(rate, "ndim", 0):
            change = shape.corr_sum(pre, post, self.reduction, f.stored)
            change = self._per_entry(rate) * change
            if self.average_update:
                self._add_averaged(change, sign, slot)
            else:
                f.entries.add_(change, alpha=sign)
        elif self.average_update:
            change = shape.corr_sum(pre, post * rate, self.reduction, f.stored)
            self._add_averaged(change, sign, slot)
        else:
            shape.add_corr_(f.entries, pre, post, rate, sign, self.reduction, f.stored)

    def _add_averaged(self, change, sign: float = 1.0, slot: str = "", rate=None):
        # Mean of the last ``average_update`` changes, added at every step
        # (``continues_update``) or each time the buffer is full.
        buffer = getattr(self, "average_buffer" + slot)
        i = getattr(self, "average_buffer_index" + slot)
        size = (self.average_update, *change.shape)
        if not self._same_entries(slot) or buffer is None or buffer.shape != size:
            # The first step; or a file from a network with another ``average_update``,
            # or with other stored weights.
            with torch.inference_mode(False):  # it may outlive that mode
                buffer = torch.zeros(size, device=change.device)
            setattr(self, "average_buffer" + slot, buffer)
            i = 0
        buffer[i] = change
        i = (i + 1) % self.average_update
        setattr(self, "average_buffer_index" + slot, i)
        if self.continues_update or i == 0:
            change = torch.mean(buffer, dim=0)
            if rate is not None:
                change = rate * change
            self.feature.entries.add_(change, alpha=sign)

    _kept_for = None  # see _same_entries

    def _same_entries(self, slot: str = "") -> bool:
        # Whether what the rule keeps, one number per stored weight, still fits the
        # weights. It does not if ``feature.value`` was given a sparse matrix with other
        # stored weights since the last call.
        value = self.feature.value
        if self._kept_for is None:
            self._kept_for = {}
        (kept,) = self._kept_for.get(slot, (value,))
        self._kept_for[slot] = (value,)
        if kept is value or not (kept.is_sparse and value.is_sparse):
            return True
        old, new = kept._indices(), value._indices()
        return torch.equal(old.to(new.device), new)

    _kept = None  # see _memory

    def _memory(self, name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
        # Room on the CPU for a result as large as the weights, the same at every step. The
        # system may take a large matrix back as soon as it is freed, and then fills a new
        # one with fresh pages at every step: that took two thirds of the time of a step
        # with 784 by 400 weights, in some runs and not in others.
        self._kept = {} if self._kept is None else self._kept
        kept = self._kept.get(name)
        if kept is None or kept.shape != shape or kept.dtype != dtype:
            with torch.inference_mode(False):  # it may outlive that mode
                kept = torch.empty(tuple(shape), dtype=dtype, device="cpu")
            self._kept[name] = kept
        return kept

    # Bytes. The memory of a smaller matrix never goes back to the system (glibc: 128 KiB),
    # so there is nothing to win, and the questions cost up to 11% of a step.
    _large_from = 2**17

    def _large_dense(self, w: torch.Tensor) -> bool:
        # Whether kept memory helps.
        return (
            w.is_cpu
            and self.connection.topology.fills_out
            and self.feature.stored is None
            and self.reduction in DEFAULT_REDUCTIONS
            and w.numel() * w.element_size() >= self._large_from
        )

    @staticmethod
    def _plain(w: torch.Tensor, *others) -> bool:
        # Whether a result can go into kept memory: the type of ``w`` holds a product with
        # every tensor, and autograd, which needs the results it saw, is not at work. Asked
        # at every step, so in the cheapest way: ``torch.result_type`` and ``isinstance``
        # took several times as long, 5% of the step of a small network.
        dtype, grad = w.dtype, torch.is_grad_enabled()
        for x in (w, *others):
            kind = getattr(x, "dtype", dtype)
            # A number of NumPy has a type too, but counts as one of Python.
            if kind is not dtype and isinstance(kind, torch.dtype):
                if torch.promote_types(kind, dtype) != dtype:
                    return False
            if grad and getattr(x, "requires_grad", False):
                return False
        return True

    def __getstate__(self) -> dict:
        # Neither a file nor a copy needs what is overwritten at every step.
        return {k: v for k, v in self.__dict__.items() if k != "_kept"}

    # Which ends of the range have to be finite: 0 for the lower, 1 for the upper.
    _finite_ends: Tuple[int, ...] = ()
    _checked_ends = None

    def _check_ends(self) -> None:
        # Looks again only when an end was changed.
        low, high = self.feature.range
        kept = self._checked_ends
        if kept is not None and unchanged(low, *kept[0]) and unchanged(high, *kept[1]):
            return
        for r in [(low, high)[i] for i in self._finite_ends]:
            if r is None or not torch.isfinite(torch.as_tensor(r)).all():
                which = " and ".join(("lower", "upper")[i] for i in self._finite_ends)
                raise ValueError(
                    f"{type(self).__name__} needs a finite {which} bound for every "
                    "weight (range = [w_min, w_max])."
                )
        self._checked_ends = [(r, change_count(r)) for r in (low, high)]

    ### Called by the feature ###

    @abstractmethod
    def update(self, **kwargs) -> None:
        # language=rst
        """
        One learning step. A rule ends its own with ``super().update(**kwargs)``: the
        decay, then the bounds, which also hold the sign of each source neuron.
        """
        w = self.feature.entries
        if self.decay != 1.0:
            w.mul_(self.decay)
        low, high = self.feature.bounds
        if low is not None or high is not None:
            w.clamp_(low, high)
            # The bounds hold a mask too: see ``Weight.compute``.
            self.feature._held = w, change_count(w)

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear everything in :attr:`state`: tensors and numbers become 0.
        """
        for name in self.state:
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                value.zero_()
            elif value is not None:
                setattr(self, name, type(value)(0))

    ### Saving ###

    @property
    def _nu_key(self) -> str:
        # The name of the learning rates in a file. It holds that of the rule, so that a
        # network with another rule does not take them for its own.
        return f"nu.{type(self).__name__}"

    @property
    def _state_names(self) -> set:
        # What ``state_tensors`` may hold.
        return {*self.state, self._nu_key}

    def _place_rates(self, nu: torch.Tensor) -> torch.Tensor:
        # Two numbers belong on the CPU, rates per weight next to the weights.
        return nu.to("cpu" if nu.dim() == 1 else self.feature.value.device)

    def state_tensors(self) -> dict:
        # language=rst
        """
        :attr:`state` as tensors, without what does not exist yet: a tensor that is
        None, a counter that is 0. With them the learning rates, if
        ``scale_learning_rates`` has changed them.
        """
        values = {name: getattr(self, name, None) for name in self.state}
        if self._nu_given is not None:
            values[self._nu_key] = self.nu
        # A number of Python with a fraction has double precision.
        kinds = {float: torch.float64}
        return {
            k: torch.as_tensor(v, dtype=kinds.get(type(v)))
            for k, v in values.items()
            if isinstance(v, torch.Tensor) or v
        }

    def load_state_tensors(self, tensors: dict) -> None:
        # language=rst
        """
        Take over a saved :attr:`state`. What was not saved starts afresh: learning rates
        go back to what they were before ``scale_learning_rates``.
        """
        # Copies first: a ``state_dict`` of this very network holds the tensors that the
        # reset clears.
        tensors = {k: v.detach().clone() for k, v in tensors.items()}
        nu = tensors.pop(self._nu_key, None)
        if nu is not None:
            self._nu_given = self._nu if self._nu_given is None else self._nu_given
            self._nu = self._place_rates(nu)
        elif self._nu_given is not None:
            self._nu, self._nu_given = self._place_rates(self._nu_given), None
        self.reset_state_variables()
        for name, saved in tensors.items():
            now = getattr(self, name, None)
            number = isinstance(now, (int, float))
            saved = saved.item() if number else saved.to(self.feature_value.device)
            setattr(self, name, saved)

    # Networks pickled whole by 0.3.5: their rules held the value and the bounds, and an
    # ``update`` bound to this method. (An ``update`` set on the object may call it.)
    def _connection_update(self, **kwargs) -> None:
        type(self).update(self, **kwargs)

    def _refuse_old_name(self) -> None:
        if type(self)._connection_update is not MCC_LearningRule._connection_update:
            raise TypeError(
                f"{type(self).__name__} defines _connection_update(), which is not "
                "called any more: name it update(), see 'A rule of your own' in "
                "bindsnet/learning/README.md"
            )

    def _adopt_old_state(self) -> None:
        # language=rst
        """
        Bring the state of a rule pickled by 0.3.5 into its present form: for a sparse
        value it held a number for every pair of neurons, now one per stored weight. The
        connection calls it when all parts are loaded.
        """
        stored = self.feature.stored
        if stored is None:
            return
        for name in self.state:
            old = getattr(self, name)
            if isinstance(old, torch.Tensor) and old.dim() > 2:
                old = old[:, 0] if old.dim() == 4 else old  # equal copies
                setattr(self, name, old[..., stored[0], stored[1]])

    def __setstate__(self, state: dict) -> None:
        self._refuse_old_name()
        state = dict(state)
        if getattr(state.get("update"), "__name__", None) == "_connection_update":
            del state["update"]
        for name in ("_decay_key", "_nu_used", "_checked_ends", "_kept_for", "_alpha"):
            state.pop(name, None)  # a change count means nothing in a copy
        if "nu" in state:  # of 0.3.5
            state["_nu"] = state.pop("nu")
        old = {k: state.pop(k) for k in ("feature_value", "min", "max") if k in state}
        self.__dict__.update(state)
        if "feature_value" in old:
            bounds = (old.get("min"), old.get("max"))
            self.feature = _BareValue(old["feature_value"], bounds)
        nu = self.__dict__.get("_nu")
        if isinstance(nu, torch.Tensor) and nu.dim() == 1:
            self._nu = nu.cpu()  # from where ``map_location`` put it, see ``nu``


class NoOp(MCC_LearningRule):
    # language=rst
    """
    No learning: the feature only decays, if ``decay`` is set.
    """

    # Also the state of rules pickled before they were set in ``__init__``.
    _feature = None
    decay = 1.0

    def __init__(
        self,
        connection: Optional[AbstractMulticompartmentConnection] = None,
        feature_value: Optional[torch.Tensor] = None,
        decay: float = 0.0,
        feature: Optional[AbstractFeature] = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        :param connection: Not used.
        :param feature_value: The value that decays, for a rule built without a feature.
        :param decay: Fraction of the value lost at each learning step.
        :param feature: The feature whose value decays.
        """
        if feature is None and feature_value is not None:
            feature = _BareValue(feature_value, (None, None))
        self.feature = feature
        if decay:
            self.decay = _kept_fraction(decay, feature)

    @property
    def feature(self):
        # language=rst
        """
        The feature whose value decays. The rule does not keep it alive: with a reference
        both ways, a deleted network would hold its memory until Python next looks for
        cycles.
        """
        held = self._feature
        return held() if isinstance(held, weakref.ref) else held

    @feature.setter
    def feature(self, feature) -> None:
        # A bare value belongs to the rule alone.
        own = feature is None or isinstance(feature, _BareValue)
        self._feature = feature if own else weakref.ref(feature)

    def __getstate__(self) -> dict:
        # The copied feature ties its rule to itself.
        weak = isinstance(self._feature, weakref.ref)
        return {k: v for k, v in self.__dict__.items() if k != "_feature" or not weak}

    def scale_learning_rates(self, factor) -> None:
        # language=rst
        """
        Nothing: this rule has no learning rate, and ``decay`` is not one.
        """

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Apply the decay. Without one nothing is done, and nothing is written. The bounds
        are for learning: a value that only decays goes on towards 0 below its lower one.
        """
        if self.decay != 1.0:
            self.feature.entries.mul_(self.decay)


class PostPre(MCC_LearningRule):
    # language=rst
    """
    Simple STDP rule involving both pre- and post-synaptic spiking activity. By default,
    pre-synaptic update is negative and the post-synaptic update is positive. Same
    equations as ``bindsnet.learning.PostPre`` (Morrison et al. 2008, eqs. 13-14): the
    update is a per-spike increment and does not depend on the simulation step ``dt``.

    With ``signal=layer`` the rate of the pre-synaptic update is ``nu[0]`` times what that
    layer holds at the step. So one cell can watch a network and set how strongly its
    synapses are weakened, as in `Ivanov & Michmizos (2021)
    <https://arxiv.org/abs/2111.01760>`_, eqs. 4 and 7: there the voltage of a cell that
    never spikes is the rate, which is ``nu=(1.0, a_plus), signal=cell, signal_var="v"``.
    A number below 0 turns the weakening into strengthening. A subclass that calls this
    ``update`` gets the same: do not multiply by the signal a second time.
    """

    _reads_signal = True

    state = (
        "average_buffer_pre",
        "average_buffer_post",
        "average_buffer_index_pre",
        "average_buffer_index_post",
    )
    average_buffer_pre = average_buffer_post = None
    average_buffer_index_pre = average_buffer_index_post = 0

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        average_update: int = 0,
        continues_update: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``PostPre`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule.

        :param connection: A ``MulticompartmentConnection`` between layers that record
            spike traces.
        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full
        """
        super().__init__(connection, *args, **kwargs)

        assert self.source.traces and self.target.traces, (
            "Both pre- and post-synaptic nodes must record spike traces "
            "(use traces='True' on source/target layers)"
        )
        self.average_update = _read_average(average_update)
        self.continues_update = continues_update

    def _check_use_of_signal(self) -> None:
        # A subclass with its own ``update`` may use the layer in another way.
        if type(self).update is PostPre.update and not self.nu[0].any():
            raise ValueError(
                "PostPre: the signal multiplies nu[0], the rate for source spikes, which is "
                "0, so the layer would change nothing. Give nu=(1.0, ...) to use what the "
                "layer holds as the rate"
            )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += -nu[0] * s_pre x_post + nu[1] * x_pre s_post``, where a signal multiplies
        ``nu[0]``.
        """
        c = self.connection
        rate_pre, rate_post = self.nu
        if self._on(0, rate_pre):
            x_post = c.post("x")
            if self._signal is not None:
                x_post = x_post * self.read_signal()
            self.add(c.pre("s"), x_post, rate_pre, -1.0, "_pre")
        if self._on(1, rate_post):
            self.add(c.pre("x"), c.post("s"), rate_post, 1.0, "_post")
        super().update(**kwargs)


def _times(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # ``a * b`` in the memory of ``b``, which has the form of the weights, if its type can
    # hold the result. A new matrix of that size at every step can cost more time than the
    # product itself.
    return b.mul_(a) if torch.result_type(a, b) == b.dtype else a * b


class WeightDependentPostPre(MCC_LearningRule):
    # language=rst
    """
    STDP with soft limits: the closer a weight is to the end of its range, the less a
    spike moves it that way. A post-synaptic spike raises the weight and a pre-synaptic
    spike lowers it (`Morrison, Diesmann & Gerstner (2008)
    <https://doi.org/10.1007/s00422-008-0233-1>`_, eqs. 13-14, with the multiplicative
    rule of Sect. 4.1.1.1):

    .. math::

        F_+(w) = \\nu_\\text{post}\\,(w_\\max - w), \\qquad
        F_-(w) = \\nu_\\text{pre}\\,(w - w_\\min)

    Here :math:`w_\\min` and :math:`w_\\max` are the two ends of the feature's ``range``.
    With ``enforce_polarity`` they stay so, on both sides of 0; what holds the sign is the
    clamp that ends every learning step. The change belongs to a spike and does not depend
    on the simulation step ``dt``. Same equations as
    ``bindsnet.learning.WeightDependentPostPre``.

    For a dense connection on a CPU with 128 KiB of weights or more, the rule keeps the
    memory of its last step for the next one: up to three matrices of the size of the
    weights. They are not saved.
    """

    _finite_ends = (0, 1)

    def __init__(
        self, connection: AbstractMulticompartmentConnection, *args, **kwargs
    ) -> None:
        # language=rst
        """
        Constructor for ``WeightDependentPostPre`` learning rule. See ``MCC_LearningRule``
        for the arguments of every rule. Both ends of the feature's ``range`` must be
        finite, for every weight.

        :param connection: A ``MulticompartmentConnection`` between layers that record
            spike traces.
        """
        super().__init__(connection, *args, **kwargs)

        assert (
            self.source.traces and self.target.traces
        ), "Both pre- and post-synaptic nodes must record spike traces."
        self._check_ends()

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += -nu[0] * s_pre x_post * (w - w_min) + nu[1] * x_pre s_post * (w_max - w)``.
        Both terms use the weights from before the step.
        """
        self._check_ends()
        c, f = self.connection, self.feature
        w, stored = f.entries, f.stored
        low, high = self.min, self.max
        if stored is not None:
            form = f.value.shape[1:]
            low, high = (
                x.expand(form)[stored] if isinstance(x, torch.Tensor) else x
                for x in (low, high)
            )
        rate_pre, rate_post = self.learning_rate(0), self.learning_rate(1)
        if self._large_dense(w) and self._step_in_kept_memory(
            w, (low, high), (rate_pre, rate_post)
        ):
            super().update(**kwargs)
            return
        self._kept = down = up = None
        if self._on(0, rate_pre):
            corr = c.topology.corr_sum(c.pre("s"), c.post("x"), self.reduction, stored)
            down = _times(corr.mul_(rate_pre), w - low)
        if self._on(1, rate_post):
            corr = c.topology.corr_sum(c.pre("x"), c.post("s"), self.reduction, stored)
            up = _times(corr.mul_(rate_post), high - w)
        if up is not None and down is not None:
            w.add_(up.sub_(down))
        elif up is not None:
            w.add_(up)
        elif down is not None:
            w.sub_(down)
        super().update(**kwargs)

    def _step_in_kept_memory(self, w, ends, rates) -> bool:
        # The step of ``update`` where ``_large_dense``. False, and nothing done, where kept
        # memory cannot be used.
        c = self.connection
        traces = [(c.pre(a), c.post(b)) for a, b in (("s", "x"), ("x", "s"))]
        if not self._plain(w, *ends, *rates, *traces[0], *traces[1]):
            return False
        # Both terms are subtracted: the one that raises a weight has the sign of
        # ``w - w_max``. So the room to either end is made in one operation.
        terms = []
        for i, name in enumerate(("down", "up")):
            if self._on(i, rates[i]):
                pre, post = traces[i]
                out = self._memory("corr", c.topology.param_shape, pre.dtype)
                corr = c.topology.corr_sum(pre, post, self.reduction, None, out)
                room = self._memory(name, w.shape, w.dtype)
                torch.sub(w, ends[i], out=room)
                terms.append(room.mul_(corr.mul_(rates[i])))
        if terms:
            w.sub_(terms[0] if len(terms) == 1 else terms[1].add_(terms[0]))
        return True


class Hebbian(MCC_LearningRule):
    # language=rst
    """
    Simple Hebbian learning rule. Pre- and post-synaptic updates are both positive. With
    ``enforce_polarity`` it learns the size of the weights: both kinds of neuron grow
    away from 0.
    """

    def __init__(
        self, connection: AbstractMulticompartmentConnection, *args, **kwargs
    ) -> None:
        # language=rst
        """
        Constructor for ``Hebbian`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule.

        :param connection: A ``MulticompartmentConnection`` between layers that record
            spike traces.
        """
        super().__init__(connection, *args, **kwargs)

        assert (
            self.source.traces and self.target.traces
        ), "Both pre- and post-synaptic nodes must record spike traces."

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += nu[0] * s_pre x_post + nu[1] * x_pre s_post``.
        """
        c, positive = self.connection, self.feature.positive
        if positive is not None:
            self.feature.entries.abs_()
        try:
            self.add(c.pre("s"), c.post("x"), self.nu[0], 1.0)
            self.add(c.pre("x"), c.post("s"), self.nu[1], 1.0)
        finally:
            if positive is not None:
                self.feature.entries.mul_(positive * 2.0 - 1.0)
        super().update(**kwargs)


class TripletSTDP(MCC_LearningRule):
    # language=rst
    """
    Triplet STDP of `Pfister & Gerstner (2006)
    <https://doi.org/10.1523/JNEUROSCI.1425-06.2006>`_, eqs. 1 to 4: STDP in which the
    change also depends on the spike before on the same side, so that it follows the firing
    rate as in slices of visual cortex:

    .. math::

        \\Delta w = -\\eta_\\text{pre}\\, o_1\\, [A_2^- + A_3^-\\, r_2]
        \\quad\\text{at a source spike}, \\qquad
        \\Delta w = \\eta_\\text{post}\\, r_1\\, [A_2^+ + A_3^+\\, o_2]
        \\quad\\text{at a target spike.}

    :math:`r_1` and :math:`o_1` are the traces of the two layers, whose ``tc_trace`` is
    :math:`\\tau_+` and :math:`\\tau_-` of the paper. :math:`r_2` and :math:`o_2` are slower
    traces of the same spikes, kept by the rule and read just before a spike is added. A
    spike adds 1 to them, whatever ``trace_scale`` of the layers is. While learning is off
    they stand still: reset the network after a pause.

    With layers built with ``traces_additive=True`` all spikes interact ("all-to-all" in
    the paper), without it only the last one of each side counts ("nearest-spike").
    With ``a3_minus = a3_plus = 0`` this is ``PostPre`` with ``nu=(a2_minus, a2_plus)``.
    """

    _default_nu = None

    state = ("slow_pre", "slow_post")
    slow_pre = slow_post = None  # r2 and o2; None until the first step

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        a2_minus: float,
        a2_plus: float,
        a3_minus: float,
        a3_plus: float,
        tc_x: Optional[float] = None,
        tc_y: Optional[float] = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``TripletSTDP`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule. ``nu`` multiplies the amplitudes: 1 for those of the
        paper. They have no defaults, because the paper has other ones for each of its two
        preparations.

        :param connection: A ``MulticompartmentConnection`` between layers that record
            spike traces, both additive or both not.
        :param a2_minus: What a source spike takes from the weight, per target trace.
        :param a2_plus: What a target spike adds to the weight, per source trace.
        :param a3_minus: What earlier source spikes add to ``a2_minus``, per ``r_2``.
        :param a3_plus: What earlier target spikes add to ``a2_plus``, per ``o_2``.
        :param tc_x: Time constant of ``r_2`` in ms. Needed unless ``a3_minus`` is 0.
        :param tc_y: Time constant of ``o_2`` in ms. Needed unless ``a3_plus`` is 0.
        """
        super().__init__(connection, *args, **kwargs)
        sizes = dict(
            a2_minus=a2_minus, a2_plus=a2_plus, a3_minus=a3_minus, a3_plus=a3_plus
        )
        for name, size in sizes.items():
            if not isinstance(size, Number) or not 0 <= size < math.inf:
                raise ValueError(
                    f"TripletSTDP: {name} takes a finite number of 0 or more, not "
                    f"{size!r:.60}: the rule itself subtracts the two at source spikes"
                )
            setattr(self, name, float(size))
        for name, tc, needs in (("tc_x", tc_x, "a3_minus"), ("tc_y", tc_y, "a3_plus")):
            if tc is None and sizes[needs]:
                raise ValueError(f"TripletSTDP: {needs} is not 0, so give {name} in ms")
            if tc is not None:
                tc = _read_constant(name, tc)
                if tc.numel() != 1:
                    raise ValueError(f"{name} takes one time constant for all neurons")
                tc = tc.item()
            setattr(self, name, tc)
        if not (self.source.traces and self.target.traces):
            raise ValueError(
                "TripletSTDP needs spike traces: build both layers with traces=True"
            )
        self._check_traces()

    def _check_traces(self) -> bool:
        # Whether the traces add up, which has to be the same on both sides.
        adds = self.source.traces_additive
        if adds != self.target.traces_additive:
            raise ValueError(
                "TripletSTDP: traces_additive says whether all spikes interact or only the "
                "nearest, and the source and the target layer say different things"
            )
        return adds

    def _with_slow(self, name: str, s, a2: float, a3: float, tc, adds: bool):
        # The spikes ``s`` times ``a2 + a3 * slow``; then the slow trace takes them up.
        if not a3:
            return s * a2
        slow = getattr(self, name)
        if slow is None or slow.shape != s.shape:  # or another batch size
            with torch.inference_mode(False):  # it may outlive that mode
                slow = torch.zeros_like(s)
            setattr(self, name, slow)
        kept = math.exp(-self.dt / tc)
        change = torch.addcmul(s * a2, s, slow, value=a3 * kept)
        if change.requires_grad:  # autograd needs the trace that was read as it is
            slow = slow * kept
            slow = slow + s if adds else slow.masked_fill(s != 0, 1.0)
            setattr(self, name, slow)
        elif adds:
            torch.add(s, slow, alpha=kept, out=slow)
        else:
            slow.mul_(kept).masked_fill_(s != 0, 1.0)
        return change

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += -nu[0] * s_pre (a2_minus + a3_minus r2) x_post + nu[1] * x_pre s_post
        (a2_plus + a3_plus o2)``.
        """
        c, f, nu, adds = self.connection, self.feature, self.nu, self._check_traces()
        s_pre, x_pre, s_post, x_post = c.pre("s"), c.pre("x"), c.post("s"), c.post("x")
        numbers = nu.dim() == 1
        rates = nu.tolist() if numbers else nu.unbind()
        on = [r != 0 if numbers else self._on(i, r) for i, r in enumerate(rates)]
        # Whether both terms can be one product: as two halves of one batch, whose sum adds
        # them up. It goes over the weights once, and that is most of the time of a step.
        # Not where a shape writes out the change of every sample: twice the memory. Nor for
        # unequal numbers of samples, whose sum over both terms may agree: two products
        # refuse them.
        one = (
            all(on)
            and numbers
            and isinstance(c.topology, Dense)
            and f.stored is None
            and self.reduction in DEFAULT_REDUCTIONS
            and len(s_pre) == len(x_post)
        )
        down, up = rates if one else (-1.0, 1.0)
        a2, a3 = -down * self.a2_minus, -down * self.a3_minus
        s_pre = self._with_slow("slow_pre", s_pre, a2, a3, self.tc_x, adds)
        a2, a3 = up * self.a2_plus, up * self.a3_plus
        s_post = self._with_slow("slow_post", s_post, a2, a3, self.tc_y, adds)
        if one:
            pre, post = torch.cat((s_pre, x_pre)), torch.cat((x_post, s_post))
            c.topology.add_corr_(f.entries, pre, post, 1.0, 1.0, torch.sum)
        else:
            if on[0]:
                self.add(s_pre, x_post, rates[0], -1.0)
            if on[1]:
                self.add(x_pre, s_post, rates[1], 1.0)
        super().update(**kwargs)


class InhibitorySTDP(MCC_LearningRule):
    # language=rst
    """
    STDP of inhibitory synapses, which matches inhibition to excitation and holds the
    firing rate near a chosen value: `Vogels et al. (2011)
    <https://doi.org/10.1126/science.1211095>`_, eq. 1. Spike by spike it is eq. 17 of
    `Agnes, Luppi & Vogels (2020)
    <https://doi.org/10.1523/JNEUROSCI.0276-20.2020>`_:

    .. math::

        \\dot w = \\eta\\,\\big[x_\\text{pre}\\,S_\\text{post} + x_\\text{post}\\,S_\\text{pre} -
        \\alpha\\,S_\\text{pre}\\big]

    with :math:`S` the spikes and :math:`x` the additive traces. Spikes of the two sides
    that are close in time, in either order, strengthen the inhibition; every source spike
    weakens it by :math:`\\alpha`. The two are equal when the target neuron fires at
    ``target_rate`` around the source spikes. That is its average rate only if its spikes
    and those of the source are not related in time. If excitation and inhibition follow
    the same signals, the average settles below it: by 14% with the input of the program
    that Vogels et al. published with their paper.

    In the papers :math:`w` is the size of an inhibitory weight. Here inhibitory weights
    are negative: stronger inhibition is a more negative weight, and the feature's
    ``range`` has to end at 0 or below it.

    The papers have :math:`\\alpha = 2\\,\\tau\\,\\rho_0`, in continuous time. In steps of
    ``dt``, where a trace already holds the spikes of its own step, that would settle at a
    lower rate: 4.88 Hz in place of 5 for steps of 1 ms. The rule therefore works out the
    :math:`\\alpha` that belongs to ``target_rate``, see :attr:`alpha`.

    With ``rate_control`` above 0 the average rate itself comes to ``target_rate``. This is
    an addition of BindsNET, not part of the papers above. It is inspired by `Harnack et al.
    (2015) <https://doi.org/10.1371/journal.pcbi.1004357>`_, where a neuron corrects its own
    average rate through its threshold, and by `Miehl & Gjorgjieva (2022)
    <https://doi.org/10.1371/journal.pcbi.1010682>`_, where the target of an inhibitory rule
    moves with the rate. Each target neuron multiplies :math:`\\alpha` by a factor
    :math:`f` of its own, which starts at 1, moves slowly and stays between 0 and 5:

    .. math::

        \\dot f = k\\,(1 - \\bar r / \\rho_0)

    with :math:`k` the ``rate_control``, :math:`\\rho_0` the ``target_rate`` and
    :math:`\\bar r` the neuron's own rate, averaged over the last 2.5 s. The samples of a
    batch share :math:`f`, as they share the weights, and so do the neurons of an output
    channel of a convolution.
    """

    # What the control carries. Tensors in the form of ``connection.post``, with one
    # sample; None until its first step.
    state = ("average_rate", "alpha_factor")
    average_rate = None  # Hz
    alpha_factor = None

    rate_control = 0.0  # of a rule saved whole before it had a control
    _average_over = 2500.0  # ms
    _largest_factor = 5.0

    _alpha = None

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        target_rate: float,
        rate_control: float = 0.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``InhibitorySTDP`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule. ``nu`` is one learning rate for the spikes of both sides,
        because with two the neurons would settle at another rate: a number, or for one
        rate per weight the same tensor twice, ``(rates, rates)``. ``norm`` and
        ``weight_decay`` are refused, because they move the settled rate too.

        :param connection: A ``MulticompartmentConnection`` between layers that record
            additive spike traces, each with one time constant.
        :param target_rate: The firing rate of the target neurons around the source
            spikes, in Hz, at which the weights stop changing. The average rate can
            differ, see above. Agnes et al. use 5 Hz.
        :param rate_control: Speed, per second, at which a slow control brings the average
            rate of each target neuron to ``target_rate``; 0, the default, is the rule of
            the papers. 0.01 was tested most. ``bindsnet/learning/README.md`` says how long
            it takes and where it fails.
        """
        super().__init__(connection, *args, **kwargs)
        self.target_rate = target_rate
        self.rate_control = rate_control
        self._check()

    def _check(self) -> None:
        for name, layer in (("source", self.source), ("target", self.target)):
            if not (layer.traces and layer.traces_additive):
                raise ValueError(
                    f"InhibitorySTDP needs spike traces that add up: build the {name} "
                    "layer with traces=True, traces_additive=True"
                )
            for option in ("tc_trace", "trace_scale"):
                x = getattr(layer, option)
                if x.min() != x.max() or not 0 < x.max() < math.inf:
                    raise ValueError(
                        f"InhibitorySTDP needs one finite {option} above 0 for all "
                        f"neurons of the {name} layer: the target rate follows from it"
                    )
        rate = self.target_rate
        if not isinstance(rate, Number) or not 0 < rate < math.inf:
            raise ValueError(
                f"target_rate takes a rate in Hz above 0, not {rate!r:.60}"
            )
        k = self.rate_control
        if not isinstance(k, Number) or not 0 <= k < math.inf:
            raise ValueError(
                f"rate_control takes a speed per second, 0 or above, not {k!r:.60}"
            )
        if not (torch.as_tensor(self.max) <= 0).all():
            raise ValueError(
                "InhibitorySTDP is for negative weights: give a range that ends at 0, "
                "range=[-w_max, 0]"
            )
        positive = getattr(self.feature, "positive", None)
        if positive is not None and positive.any():
            raise ValueError(
                "InhibitorySTDP is for negative weights, and enforce_polarity holds some "
                "source neurons at 0 or above. A neuron whose weights start at 0 counts "
                "as excitatory: start below 0, or give the signs, "
                "enforce_polarity=torch.zeros(source.n, 1, dtype=torch.bool)"
            )
        for option, used in (
            ("norm", getattr(self.feature, "norm", None) is not None),
            ("decay", self.decay != 1.0),
        ):
            if used:
                raise ValueError(
                    f"InhibitorySTDP and {option} pull the weights to different places: "
                    f"the neurons would not come to target_rate. Leave out {option}"
                )

    def _read_rates(self, nu) -> torch.Tensor:
        return self._one_for_both(super()._read_rates(nu), "nu")

    def _read_factor(self, factor) -> torch.Tensor:
        return self._one_for_both(super()._read_factor(factor), "scale_learning_rates")

    @staticmethod
    def _one_for_both(pair: torch.Tensor, name: str) -> torch.Tensor:
        if not torch.equal(pair[0], pair[1]):
            raise ValueError(
                "InhibitorySTDP has one learning rate for the spikes of both sides: give "
                f"{name} one number, or a pair of equal ones"
            )
        return pair

    @property
    def alpha(self) -> float:
        # language=rst
        """
        By how much a source spike weakens the inhibition, in units of the learning rate:
        ``target_rate * dt * (m_pre + m_post)``, with ``dt`` in seconds and ``m =
        trace_scale / (1 - exp(-dt / tc_trace))`` for the trace of each side. For equal
        traces of size 1 that is ``2 * target_rate * dt / (1 - exp(-dt / tc_trace))``,
        which is 0.205 for 5 Hz, steps of 1 ms and 20 ms. With ``rate_control`` each target
        neuron multiplies it by its ``alpha_factor``.
        """
        # Every step asks, so the constants are read past ``Module.__getattr__``.
        source, target, kept = self.source, self.target, self._alpha
        a, b = source._buffers, target._buffers
        traces = a["trace_scale"], a["trace_decay"], b["trace_scale"], b["trace_decay"]
        constants = (self.max, *traces)
        additive = source.traces_additive, target.traces_additive
        key = self.dt, self.target_rate, self.rate_control, *additive
        if (
            kept is None
            or kept[0] != key
            or not all(map(unchanged, constants, kept[1], kept[2]))
        ):
            self._check()
            m = [(traces[i] / (1 - traces[i + 1])).max().item() for i in (0, 2)]
            alpha = self.target_rate * self.dt / 1000 * sum(m)
            counts = [change_count(x) for x in constants]
            self._alpha = kept = key, constants, counts, alpha
        return kept[3]

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w -= nu * (x_pre s_post + s_pre (x_post - alpha))``.
        """
        c, rate = self.connection, self.nu[0]
        alpha = self.alpha
        if self._on(0, rate):
            if self.rate_control:
                alpha = alpha * self._control(c.post("s"))
            self.add(c.pre("s"), c.post("x") - alpha, rate, -1.0)
            self.add(c.pre("x"), c.post("s"), rate, -1.0)
        super().update(**kwargs)

    def _control(self, s_post: torch.Tensor) -> torch.Tensor:
        # One step of the slow control; the factor of each target neuron. Beyond the
        # neurons, a convolution has dimensions of position: those share their weights.
        # In double precision, because the change of a step is below the last digit of a
        # single one.
        shared = (0, *range(2, s_post.dim()))
        s = s_post.mean(shared, keepdim=True, dtype=torch.float64)
        if self.alpha_factor is None:
            with torch.inference_mode(False):  # they may outlive that mode
                self.alpha_factor = torch.ones(s.shape, dtype=s.dtype, device=s.device)
                self.average_rate = self.alpha_factor * self.target_rate
        dt, mean, factor = self.dt, self.average_rate, self.alpha_factor
        kept = math.exp(-dt / self._average_over)
        mean.mul_(kept).add_(s, alpha=(1 - kept) * 1000 / dt)
        k = self.rate_control * dt / 1000
        factor.add_(k).sub_(mean, alpha=k / self.target_rate)
        factor.clamp_(0.0, self._largest_factor)
        return factor.to(s_post.dtype)

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clears nothing: what the slow control has learned stays, like the weights.
        """

    def load_state_tensors(self, tensors: dict) -> None:
        # language=rst
        """
        As for every rule. A control that was not saved starts afresh.
        """
        self.average_rate = self.alpha_factor = None
        super().load_state_tensors(tensors)


class BTSP(MCC_LearningRule):
    # language=rst
    """
    Behavioral time scale plasticity: one plateau potential in a target neuron strengthens
    the inputs that were active seconds before or after it, and the total weight that the
    connection gives that neuron stays the same. `Madar, Jiang, Dong & Sheffield (2025)
    <https://doi.org/10.1038/s41593-025-01894-6>`_, eqs. 11 and 16 to 18; discovered by
    Bittner et al. (2017).

    .. math::

        \\Delta w = A\\,P_\\text{pre}\\,S_\\text{plateau} +
        A\\,b\\,P_\\text{plateau}\\,S_\\text{pre}, \\qquad
        w \\leftarrow (w + \\Delta w)\\,\\frac{\\sum w(t_0)}{\\sum (w + \\Delta w)}

    The sums run over the weights of one target neuron on this connection, and both traces
    :math:`P` belong to the rule, so the layers need none. :math:`A` is the learning rate
    ``nu``, which has to be given: in the paper it is 0.24 of the largest starting weight.
    :math:`b` is ``gain_after``.

    The plateaus come from another layer, ``signal``, with one neuron per target neuron:
    an ``Input`` layer for plateaus that you give, or any layer whose spikes start them.
    **One step above 0 is one plateau.** A plateau of 300 ms is one event, so give it one
    step, not 300. Its size counts: a 2 adds twice what a 1 adds. An input spike and a
    plateau in the same step are one pair, with the input first: they add :math:`A`.

    With several samples the growth of all is added up (or put together by your own
    ``reduction``) before the weights are scaled once.

    The traces last for seconds, and with ``network.learning = False`` they stand still:
    the rule sees neither spikes nor plateaus nor the time that goes by. Call
    ``reset_state_variables()`` before learning goes on.

    The paper has eq. 15 for one pair of spikes, which disagrees with these equations: for
    an input before the plateau its exponent has the wrong sign, and for one after it
    :math:`b` is missing.
    """

    _default_nu = None

    # The input trace; the plateau trace, times ``gain_after``, None until there is a
    # plateau; and what the weights of each target neuron add up to, None before the first
    # step.
    state = ("p_pre", "p_plateau", "total")
    p_pre = p_plateau = total = None
    _takes_reward = True  # a signal, which ``Updating`` cannot give in time
    _last = None  # the plateaus of the last step, see _look_for_long_plateau
    _warned = False

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        gain_after: float = 1.1,
        tc_pre: float = 1310.0,
        tc_plateau: float = 690.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``BTSP`` learning rule. See ``MCC_LearningRule`` for the arguments
        of every rule. The defaults here are the values of the paper (its Fig. 3).

        :param connection: A ``MulticompartmentConnection`` with weights of 0 or more, and
            no lower limit above 0. On a convolution, where target neurons share weights,
            the rule has no meaning.
        :param signal: The layer that gives the plateaus.
        :param gain_after: How many times more an input after a plateau adds than one
            before it: :math:`b` in the paper.
        :param tc_pre: Time constant of the input trace, in ms: how long before a plateau
            an input still counts.
        :param tc_plateau: Time constant of the plateau trace, in ms: how long after a
            plateau an input still counts.
        """
        super().__init__(connection, *args, **kwargs)
        self.gain_after = gain_after
        self.tc_pre = _read_constant("tc_pre", tc_pre).item()
        self.tc_plateau = _read_constant("tc_plateau", tc_plateau).item()
        if not 0 <= gain_after < math.inf:
            raise ValueError("gain_after takes a finite number of 0 or more")
        shape = connection.topology
        if shape.target_form is None:
            raise ValueError(
                "BTSP keeps the total weight of each target neuron, and on a "
                f"{type(shape).__name__} connection target neurons may share a weight"
            )
        self._refuse_other_scaling()

    def _refuse_other_scaling(self) -> None:
        # ``norm``, ``decay`` and the range can be set at any time.
        for option, used in (
            ("norm", getattr(self.feature, "norm", None) is not None),
            ("decay", self.decay != 1.0),
        ):
            if used:
                raise ValueError(
                    "BTSP keeps the total weight of each target neuron as it was at the "
                    f"start: leave out {option}"
                )
        low = self.min
        if (low > 0).any() if isinstance(low, torch.Tensor) else low > 0:
            raise ValueError(
                "BTSP scales the weights down to keep their total: a lower limit above 0 "
                "would not hold"
            )

    def _read_rates(self, nu) -> torch.Tensor:
        nu = super()._read_rates(nu)
        if (nu < 0).any():
            raise ValueError("BTSP only strengthens: nu takes rates of 0 or more")
        return nu

    def _read_factor(self, factor) -> torch.Tensor:
        factor = super()._read_factor(factor)
        if (factor < 0).any():
            raise ValueError("BTSP only strengthens: no factor below 0 for its rates")
        return factor

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += nu[1] * p_pre * plateau + nu[0] * gain_after * p_plateau * s_pre``, then the
        weights of each target neuron are scaled to their total before the first step.
        """
        s_pre, plateau = self.connection.pre("s"), self.read_signal()
        now = bool(plateau.any())
        if now or self.total is None:  # not at every step, which would make a GPU wait
            self._refuse_other_scaling()
        if now and not ((plateau >= 0) & plateau.isfinite()).all():
            raise ValueError(
                f"BTSP takes finite numbers of 0 or more as plateaus, and the signal layer "
                f"holds {plateau.min().item():g} to {plateau.max().item():g}"
            )
        if self.total is None:
            self._read_total(**kwargs)
        elif now:
            self._refuse_negative(self.feature.entries)  # set by hand since then
        if self.p_pre is not None and self.p_pre.size(0) != s_pre.size(0):
            self.p_pre = self.p_plateau = None  # another batch size
        if self.p_pre is None:
            with torch.inference_mode(False):  # it may outlive that mode
                self.p_pre = torch.zeros_like(s_pre)
        self.p_pre.mul_(math.exp(-self.dt / self.tc_pre)).add_(s_pre)
        if self.p_plateau is None:
            if not now:
                return  # nothing can grow yet
            with torch.inference_mode(False):  # it may outlive that mode
                self.p_plateau = torch.zeros_like(self.connection.post("s"))
        else:
            self.p_plateau.mul_(math.exp(-self.dt / self.tc_plateau))
            self.add(s_pre, self.p_plateau, self.nu[0], 1.0)
        last, self._last = self._last, None
        if now:
            plateau = plateau.expand_as(self.p_plateau)
            if not self._warned:
                self._last = plateau.clone()  # a layer may write into its spikes
                self._look_for_long_plateau(last)
            self.add(self.p_pre, plateau, self.nu[1], 1.0)
            self.p_plateau.add_(plateau, alpha=self.gain_after)
        super().update(**kwargs)

        # The bounds came first: they hold the synapses that do not exist.
        f, w = self.feature, self.feature.entries
        total = self._sum(w)
        total[total <= self.total * (2 / torch.finfo(total.dtype).max)] = 1.0
        factor = self.total / total
        w.mul_(factor if f.stored is None else factor[self._place()])
        if f.bounds[1] is not None:
            w.clamp_(max=f.bounds[1])  # a factor of 1 may be rounded up
        f._held = w, change_count(w)

    def _place(self) -> torch.Tensor:
        # Of each stored entry of a sparse value: which target neuron, of which copy.
        value = self.feature.value
        place = self.feature.stored[1]
        return place if len(value) == 1 else value._indices()[0] * self.target.n + place

    def _sum(self, w: torch.Tensor) -> torch.Tensor:
        # Of the weights of each target neuron.
        value, form = self.feature.value, self.connection.topology.target_form
        if value.is_sparse:
            total = w.new_zeros(len(value) * self.target.n)
            return total.index_add_(0, self._place(), w)
        others = [i - len(form) for i, size in enumerate(form) if size == 1]
        return w.sum(others, keepdim=True)

    def _read_total(self, **kwargs) -> None:
        super().update(**kwargs)  # the bounds
        w = self.feature.entries
        self._refuse_negative(w)
        total = self._sum(w)
        if not total.any():
            raise ValueError(
                "BTSP keeps the total weight of each target neuron, and all weights are "
                "0: nothing could be learned"
            )
        self.total = total

    def _refuse_negative(self, w: torch.Tensor) -> None:
        if (w < 0).any():
            raise ValueError(
                "BTSP takes weights of 0 or more: it scales them by their total"
            )

    def _look_for_long_plateau(self, last: Optional[torch.Tensor]) -> None:
        now = self._last
        if last is None or last.shape != now.shape or last.device != now.device:
            return
        if ((last != 0) & (now != 0)).any():
            self._warned = True
            warnings.warn(
                "BTSP: the signal layer is above 0 in two steps in a row for the same "
                "target neuron. Every step counts as a plateau of its own; give a long "
                "plateau one step"
            )

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear the two traces. The total weight of each target neuron stays what it is. To
        take it anew, after you changed the weights by hand, set ``total`` to None.
        """
        self.p_pre = self.p_plateau = self._last = None

    def load_state_tensors(self, tensors: dict) -> None:
        self.total = None
        super().load_state_tensors(tensors)


class DiehlAndCook(MCC_LearningRule):
    # language=rst
    """
    Post-synaptic-spike-only STDP of `Diehl & Cook (2015)
    <https://www.frontiersin.org/articles/10.3389/fncom.2015.00099/full>`_, Sect. 2.3:

    .. math::

        \\Delta w = \\eta\\,(x_\\text{pre} - x_\\text{tar})\\,(w_\\max - w)^\\mu

    applied on every post-synaptic spike, with :math:`x_\\text{pre}` the source
    spike trace (the paper's trace adds 1 per spike: use ``traces_additive=True``),
    :math:`x_\\text{tar}` the target trace value, :math:`w_\\max` the upper end of
    ``range``, and :math:`\\mu` the weight-dependence exponent. Pre-synaptic spikes do
    not change the weight. Multicompartment twin of
    ``bindsnet.learning.DiehlAndCook``.
    """

    _default_range = (0.0, 1.0)
    _finite_ends = (1,)

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        x_tar: float = 0.0,
        mu: float = 1.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for the ``DiehlAndCook`` learning rule. See ``MCC_LearningRule`` for
        the arguments of every rule. The upper end of the feature's ``range``
        (:math:`w_\\max`) must be finite. Of the learning rates only the second
        (post-synaptic) is used, as :math:`\\eta`.

        :param connection: A ``MulticompartmentConnection`` whose source layer records
            spike traces.
        :param x_tar: Target pre-synaptic trace :math:`x_\\text{tar}`.
        :param mu: Weight-dependence exponent :math:`\\mu`.
        """
        super().__init__(connection, *args, **kwargs)

        assert self.source.traces, "Pre-synaptic nodes must record spike traces."
        self._check_ends()
        if not math.isfinite(x_tar):
            raise ValueError(f"x_tar takes a finite trace value, not {x_tar}")
        if not (math.isfinite(mu) and mu >= 0):
            raise ValueError(f"mu takes a finite exponent of 0 or more, not {mu}")
        self.x_tar = float(x_tar)
        self.mu = float(mu)

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += nu[1] * (x_pre - x_tar) s_post * (w_max - w) ** mu``.
        """
        self._check_ends()
        rate = self.learning_rate(1)
        if self._on(1, rate):
            self._add_change(rate)
        super().update(**kwargs)

    def _add_change(self, rate) -> None:
        c, f, w = self.connection, self.feature, self.feature.entries
        pre, post, high = c.pre("x") - self.x_tar, c.post("s"), self.max
        if self._large_dense(w) and self._plain(w, high, rate, pre, post):
            return self._step_of_large(w, high, rate, pre, post)
        self._kept = None
        if f.stored is not None and isinstance(high, torch.Tensor):
            high = high.expand(f.value.shape[1:])[f.stored]
        self._step(w, high, rate, pre, post)

    def _step(self, w, high, rate, pre, post) -> None:
        shape, stored = self.connection.topology, self.feature.stored
        corr = shape.corr_sum(pre, post, self.reduction, stored)
        room = high - w
        if self.mu != 1.0:
            room = room.clamp(min=0.0) ** self.mu
        w.add_(rate * corr * room)

    def _step_of_large(self, w, high, rate, pre, post) -> None:
        # In a batch some neuron nearly always spikes. For small weights and other shapes
        # the question costs up to 4% of a step, unless most steps are silent.
        spikes = int(torch.count_nonzero(post)) if len(post) == 1 else post.numel()
        if not spikes:
            return
        # With one thread it is faster to take the weights of a few neurons out and to put
        # them back than to go through all of them. With several threads it is slower.
        few = 10 * spikes <= post.size(1) and w.dim() == 2
        if few and torch.get_num_threads() == 1:
            who = post[0].nonzero()[:, 0]
            rate, high = (
                x.expand(w.shape)[:, who] if getattr(x, "ndim", 0) else x
                for x in (rate, high)
            )
            part = w.index_select(1, who)
            self._step(part, high, rate, pre, post.index_select(1, who))
            w.index_copy_(1, who, part)
            return
        shape = self.connection.topology
        corr = self._memory("corr", shape.param_shape, pre.dtype)
        room = self._memory("room", w.shape, w.dtype)
        shape.corr_sum(pre, post, self.reduction, None, corr)
        torch.sub(w, high, out=room)
        if self.mu != 1.0:
            room.neg_().clamp_(min=0.0).pow_(self.mu).neg_()
        w.sub_(room.mul_(corr.mul_(rate)))


### Reward rules ###


def _read_reward(rule, kwargs: dict, samples: int):
    # The reward of this step, in the form that multiplies an eligibility.
    if "reward" not in kwargs:
        raise ValueError(
            f"{type(rule).__name__} learns from a reward: give one with "
            "Network.run(..., reward=...)"
        )
    reward = kwargs["reward"]
    if isinstance(reward, np.ndarray) and reward.dtype.kind in "biuf":
        # Always a copy: torch warns if it shares an array that cannot be written to.
        reward = (
            reward.item()
            if reward.size == 1
            else torch.tensor(
                reward,
                dtype=torch.get_default_dtype(),
                device=rule.feature_value.device,
            )
        )
    if not isinstance(reward, (float, int, torch.Tensor, Number)):
        raise TypeError(
            f"reward takes a number, a tensor or an array, not {reward!r:.60}"
        )
    return _fit_reward(reward, rule.connection.topology, rule.feature.stored, samples)


def _signal_as_reward(rule):
    # The signal of this step, in the form that multiplies an eligibility.
    signal, stored = rule.read_signal(), rule.feature.stored
    shape = rule.connection.topology
    if rule._signal.n == 1:
        n_dims = 1 if stored is not None else len(shape.param_shape)
        return signal.view(-1, *[1] * n_dims)
    if stored is not None:
        return signal[:, stored[1]]
    return signal.view(-1, *shape.target_form)


def _fit_reward(reward, shape, stored, samples):
    # A reward per sample arrives as ``[batch, 1, 1]`` and gets one 1 for each dimension
    # that a correlation has after the batch. Any other tensor broadcasts to
    # ``[batch, *param_shape]``, so ``[target.n]`` is a reward per target neuron.
    if not isinstance(reward, torch.Tensor) or reward.dim() == 0:
        return reward
    one_each = reward.dim() >= 3 and reward.numel() == len(reward)
    if one_each or reward.dim() > len(shape.param_shape):
        if len(reward) not in (1, samples):
            raise ValueError(
                f"rewards for {len(reward)} samples, the batch has {samples}"
            )
    if one_each:
        n_dims = 1 if stored is not None else len(shape.param_shape)
        return reward if reward.dim() == n_dims + 1 else reward.view(-1, *[1] * n_dims)
    form = (samples, *shape.param_shape)
    if reward.dim() > len(form) or any(
        a not in (1, b) for a, b in zip(reward.shape[::-1], form[::-1])
    ):
        raise ValueError(
            f"reward of shape {tuple(reward.shape)} does not fit weights of shape "
            f"{form[1:]} and {samples} samples. One reward per sample has shape "
            f"{(samples, *[1] * len(form[1:]))}"
        )
    if stored is not None and reward.numel() > 1:
        return spread(reward, shape.param_shape)[..., stored[0], stored[1]]
    return reward


def _update_decays(rule) -> None:
    # exp(-dt / tc) of each trace, computed again only when dt, the device or a time
    # constant changes. Worked out on the CPU, as in the older rules, so that every device
    # takes the same numbers.
    names = ("tc_plus", "tc_minus", "tc_e_trace")
    constants = [getattr(rule, n, None) for n in names]
    device = rule.feature_value.device
    key, kept = (rule.dt, device), rule._decay_key
    if (
        kept is None
        or kept[0] != key
        or not all(unchanged(tc, *was) for tc, was in zip(constants, kept[1]))
    ):
        rule._decay_key = (key, [(tc, change_count(tc)) for tc in constants])
        rule._decay_plus, rule._decay_minus, rule._decay_e_trace = (
            (
                None
                if tc is None
                else torch.exp(-rule.dt / torch.as_tensor(tc).cpu()).to(device)
            )
            for tc in constants
        )


def _step_traces(rule, s_pre: torch.Tensor, s_post: torch.Tensor, kwargs: dict) -> None:
    # P+ and P- after this step's spikes (Florian 2007, eqs. 3.11 and 3.12), with
    # a_plus = 1 and a_minus = -1 unless they are given.
    a_plus, a_minus = kwargs.get("a_plus", None), kwargs.get("a_minus", None)
    device = rule.p_plus.device
    if a_plus is not None:
        s_pre = torch.as_tensor(a_plus, device=device) * s_pre
    rule.p_plus.mul_(rule._decay_plus).add_(s_pre)
    rule.p_minus.mul_(rule._decay_minus)
    if a_minus is None:
        rule.p_minus.sub_(s_post)
    else:
        rule.p_minus.add_(torch.as_tensor(a_minus, device=device) * s_post)


class MSTDP(MCC_LearningRule):
    # language=rst
    """
    Reward-modulated STDP. Adapted from `(Florian 2007)
    <https://florian.io/papers/2007_Florian_Modulated_STDP.pdf>`_.

    Same formula as ``learning.MSTDP``, in other steps, so the weights of the two differ
    in the last digits. In a long run a spike can then move, and the two runs part. In
    test runs on random input this did not happen before step 3,036 with one sample, 212
    with 16 and 64 with 64. ``learning.MSTDP`` parts from a double-precision run in the
    same way.
    """

    # The eligibility of a step is made from P+, P- and the spikes of that step, so only
    # these are kept, not a value per weight. None: nothing yet.
    state = (
        "p_plus",
        "p_minus",
        "_prev_source_s",
        "_prev_target_s",
        "average_buffer",
        "average_buffer_index",
    )
    p_plus = p_minus = _prev_source_s = _prev_target_s = None
    average_buffer = None
    average_buffer_index = 0
    zero_lag = False
    _takes_reward = True  # which ``Updating`` cannot give
    _decay_key = None

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        tc_plus: float = 20.0,
        tc_minus: float = 20.0,
        zero_lag: bool = False,
        average_update: int = 0,
        continues_update: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``MSTDP`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule.

        :param connection: A ``MulticompartmentConnection``.
        :param tc_plus: Time constant for pre-synaptic firing trace.
        :param tc_minus: Time constant for post-synaptic firing trace.
        :param zero_lag: :code:`False` is the discrete eq. 3.9 of Florian (2007): the
            reward of a step meets the eligibility of the step before. :code:`True` lets
            it meet the eligibility that includes the step's own spikes.
        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full
        """
        super().__init__(connection, *args, **kwargs)
        self.tc_plus = _read_constant("tc_plus", tc_plus, zero=True)
        self.tc_minus = _read_constant("tc_minus", tc_minus, zero=True)
        self.zero_lag = zero_lag
        self.average_update = _read_average(average_update)
        self.continues_update = continues_update

    def _past(self, signal=None) -> tuple:
        # What the eligibility of the last step is made from, in the order of
        # ``Topology.eligibility``. A signal multiplies the target side: that gives the
        # same change as a reward, on every shape, and needs no eligibility per sample.
        s_post, p_minus = self._prev_target_s, self.p_minus
        if signal is not None:
            s_post, p_minus = s_post * signal, p_minus * signal
        return self.p_plus, s_post, self._prev_source_s, p_minus

    @staticmethod
    def _is_large(signal: Optional[torch.Tensor], rate: torch.Tensor) -> bool:
        # Whether the two parts of the eligibility, which hold the signal and may cancel,
        # have to be added up before they meet the weights: ``Dense.add_rewarded_`` says
        # the same of a reward. Asking makes a GPU wait, so there they always are.
        if signal is None:
            return False
        return not signal.is_cpu or bool(signal.abs().max() * rate.abs() > 1)

    @property
    def eligibility(self) -> Optional[torch.Tensor]:
        # language=rst
        """
        Point eligibility of the last step, one per sample; None before the first.
        """
        if self._prev_target_s is None:
            return None
        shape, stored = self.connection.topology, self.feature.stored
        return shape.eligibility(*self._past(), per_sample=True, stored=stored)

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += nu[0] * reward * eligibility``.

        Keyword arguments:

        :param Union[float, torch.Tensor, np.ndarray] reward: Reward signal from
            reinforcement learning task.
            A per-sample reward has shape ``[batch, 1, 1]``. Any other tensor
            broadcasts to ``[batch, *weights]``: ``[target.n]`` rewards each target
            neuron by itself.
        :param float a_plus: Learning rate (post-synaptic).
        :param float a_minus: Learning rate (pre-synaptic).
        """
        c, f = self.connection, self.feature
        s_pre, s_post = c.pre("s"), c.post("s")
        signal = None
        if self._signal is None:
            reward = _read_reward(self, kwargs, s_pre.size(0))
        else:
            reward, signal = 1.0, self.read_signal()
        _update_decays(self)
        past = self._prev_source_s
        if past is not None and past.size(0) != s_pre.size(0):  # another batch size
            self.p_plus = self.p_minus = None
            self._prev_source_s = self._prev_target_s = None
        if self.p_plus is None or self.p_plus.size(0) != s_pre.size(0):
            self.p_plus = torch.zeros_like(s_pre)
        if self.p_minus is None or self.p_minus.size(0) != s_post.size(0):
            self.p_minus = torch.zeros_like(s_post)
        if self.zero_lag:
            self._remember(s_pre, s_post, kwargs)

        rate = self.learning_rate(0)
        if self.average_update:
            if self._prev_target_s is None:
                form = c.topology.param_shape if f.stored is None else f.entries.shape
                change = s_pre.new_zeros(form)
            else:
                change = c.topology.rewarded_sum(
                    self._past(signal), reward, self.reduction, f.stored
                )
            self._add_averaged(change, rate=rate)
        elif self._prev_target_s is not None and (
            rate.dim() or self._is_large(signal, rate)
        ):
            change = c.topology.rewarded_sum(
                self._past(signal), reward, self.reduction, f.stored
            )
            f.entries.add_(rate * change)
        elif self._prev_target_s is not None:
            c.topology.add_rewarded_(
                f.entries, self._past(signal), rate, reward, self.reduction, f.stored
            )

        if not self.zero_lag:
            self._remember(s_pre, s_post, kwargs)
        super().update(**kwargs)

    def _remember(self, s_pre, s_post, kwargs) -> None:
        _step_traces(self, s_pre, s_post, kwargs)
        # Copies: a layer may write into its spikes in place.
        self._prev_source_s, self._prev_target_s = s_pre.clone(), s_post.clone()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear every variable that carries across time steps, so a new episode
        starts from the same state as a freshly-built rule.
        """
        super().reset_state_variables()
        self._prev_source_s = self._prev_target_s = None

    def _adopt_old_state(self) -> None:
        super()._adopt_old_state()
        # With averaging, a reduction or a sparse value, 0.3.5 kept the eligibility in
        # place of the spikes it is made from. The layers still hold those.
        if self.__dict__.pop("eligibility", None) is not None:
            c = self.connection
            self._prev_source_s = c.pre("s").clone()
            self._prev_target_s = c.post("s").clone()


class MSTDPET(MCC_LearningRule):
    # language=rst
    """
    Reward-modulated STDP with eligibility trace. Adapted from
    `(Florian 2007) <https://florian.io/papers/2007_Florian_Modulated_STDP.pdf>`_.
    """

    state = (
        "p_plus",
        "p_minus",
        "eligibility",
        "eligibility_trace",
        "average_buffer",
        "average_buffer_index",
    )
    p_plus = p_minus = eligibility = eligibility_trace = None
    average_buffer = None
    average_buffer_index = 0
    zero_lag = False
    _takes_reward = True  # which ``Updating`` cannot give
    _keeps_eligibility = True
    _decay_key = None

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        tc_plus: float = 20.0,
        tc_minus: float = 20.0,
        tc_e_trace: float = 25.0,
        zero_lag: bool = False,
        average_update: int = 0,
        continues_update: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``MSTDPET`` learning rule. See ``MCC_LearningRule`` for the
        arguments of every rule.

        :param connection: A ``MulticompartmentConnection``.
        :param tc_plus: Time constant for pre-synaptic firing trace.
        :param tc_minus: Time constant for post-synaptic firing trace.
        :param tc_e_trace: Time constant for the eligibility trace.
        :param zero_lag: :code:`False` is Florian (2007), eqs. 2.7-2.8: the trace of a
            step takes in the eligibility of the step before. :code:`True` takes in the
            eligibility that includes the step's own spikes.
        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full
        """
        super().__init__(connection, *args, **kwargs)
        self.tc_plus = _read_constant("tc_plus", tc_plus, zero=True)
        self.tc_minus = _read_constant("tc_minus", tc_minus, zero=True)
        self.tc_e_trace = _read_constant("tc_e_trace", tc_e_trace)
        self.zero_lag = zero_lag
        self.average_update = _read_average(average_update)
        self.continues_update = continues_update

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``z = z * exp(-dt / tc_e_trace) + eligibility / tc_e_trace``, then
        ``w += nu[0] * dt * reward * z``.

        Keyword arguments:

        :param Union[float, torch.Tensor, np.ndarray] reward: Reward signal from
            reinforcement learning task.
            A per-sample reward has shape ``[batch, 1, 1]``. Any other tensor
            broadcasts to ``[batch, *weights]``: ``[target.n]`` rewards each target
            neuron by itself.
        :param float a_plus: Learning rate (post-synaptic).
        :param float a_minus: Learning rate (pre-synaptic).
        """
        c, shape, f = self.connection, self.connection.topology, self.feature
        s_pre, s_post = c.pre("s"), c.post("s")
        _update_decays(self)
        form = shape.param_shape if f.stored is None else f.entries.shape
        if self._signal is None:
            reward = _read_reward(self, kwargs, len(s_pre))
        else:
            reward = _signal_as_reward(self)
        several = isinstance(reward, torch.Tensor) and reward.numel() > 1
        # One trace per sample, unless the shape may sum the batch first and nothing
        # treats the samples differently.
        per_sample = (
            shape.keeps_samples or self.reduction not in DEFAULT_REDUCTIONS or several
        )
        n, trace = len(s_pre) if per_sample else 1, self.eligibility_trace
        if (
            not self._same_entries()  # a sparse weight got other stored ones
            or trace is None
            or self.p_plus is None
            or len(self.p_plus) != len(s_pre)
            or trace.shape[1:] != form
        ):
            self.p_plus, self.p_minus = torch.zeros_like(s_pre), torch.zeros_like(
                s_post
            )
            self.eligibility = s_pre.new_zeros(n, *form)
            self.eligibility_trace = s_pre.new_zeros(n, *form)
        elif len(trace) != n:
            if trace.any() or self.eligibility.any():
                raise ValueError(
                    "MSTDPET cannot change between one reward and a reward per sample in "
                    "the middle of a run on this connection shape: reset first"
                )
            # Nothing is remembered yet, or it was reset.
            self.eligibility = s_pre.new_zeros(n, *form)
            self.eligibility_trace = s_pre.new_zeros(n, *form)
        if self.zero_lag:
            self._remember(s_pre, s_post, kwargs, per_sample)

        self.eligibility_trace *= self._decay_e_trace
        # In place without zero_lag: it is made anew at the end of this step.
        e, tc = self.eligibility, self.tc_e_trace
        self.eligibility_trace += e / tc if self.zero_lag else e.div_(tc)
        trace, summed = self.eligibility_trace, False
        rate = self.learning_rate(0) * self.dt
        if len(trace) > 1 and self.reduction in DEFAULT_REDUCTIONS:
            # The batch first, so that only one sum of the size of the weights is made.
            if not several:
                trace = trace.sum(0, keepdim=True)
            else:
                summed = one_per_sample(reward, len(form))
        if summed and rate.dim():
            r = reward.view(1, -1).to(trace)
            change = rate * (r @ trace.flatten(1)).view(form)
        elif summed:
            r = (rate * reward).view(1, -1).to(trace)
            change = (r @ trace.flatten(1)).view(form)
        else:
            change = reduce_batch(self.reduction, shape.rewarded(rate, reward, trace))
        if self.average_update:
            self._add_averaged(change)
        else:
            f.entries.add_(change)

        if not self.zero_lag:
            self._remember(s_pre, s_post, kwargs, per_sample)
        super().update(**kwargs)

    def _remember(self, s_pre, s_post, kwargs, per_sample) -> None:
        _step_traces(self, s_pre, s_post, kwargs)
        self.eligibility = self.connection.topology.eligibility(
            self.p_plus,
            s_post,
            s_pre,
            self.p_minus,
            per_sample,
            self.feature.stored,
            out=self.eligibility,
        )


class Rmax(MCC_LearningRule):
    # language=rst
    """
    R-max, a reward-modulated rule derived from reward maximization, by `(Vasilaki et al.,
    2009) <https://doi.org/10.1371/journal.pcbi.1000586>`_, eqs. 7 and 8:

    .. math::

        \\dot e = -\\frac{e}{\\tau_e} + \\Big[Y(t) -
        \\frac{\\rho(t)}{1 + \\tau_c\\,\\rho(t)}\\Big] \\sum_f \\epsilon(t - t^f),
        \\qquad \\dot w = \\eta\\, R(t)\\, e(t)

    with :math:`Y` the target spikes, :math:`\\rho` the rate at which the target neuron
    fires at its present voltage (eq. 13, ``SRM0Nodes``), and the sum over the source
    spikes the source trace. The factor :math:`g'/g` of eq. 8 is constant for these
    neurons and belongs to the learning rate. In a time step ``dt`` the probability of a
    spike, ``s_prob``, stands for :math:`\\rho\\,dt`.

    The paper has one kernel :math:`\\epsilon` for the voltage and for the rule. The rule
    therefore reads the source trace as it was when the spikes were delivered that the
    present voltage holds. For equal kernels, set ``tc_trace`` of the source layer equal to
    ``tc_decay`` of the target layer; their defaults are 20 and 10. Building the rule warns
    if they differ.

    Multicompartment version of ``bindsnet.learning.Rmax``, which reads the source trace
    after this step's spikes. In ``Network.run`` that is one step too early, unless
    ``one_step=True``; only then are the two rules equal. This one works on every
    connection shape that learns. One eligibility trace is kept per sample, so the reward
    may change between one number and one per sample at any step. With another number of
    samples the trace starts afresh.
    """

    # One per sample, ``[batch, *weights]``, or ``[batch, stored]`` for a sparse value.
    # None: nothing yet.
    state = ("eligibility_trace",)
    eligibility_trace = None
    _takes_reward = True  # which ``Updating`` cannot give
    _keeps_eligibility = True
    _decay_key = None

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        *args,
        tc_c: float = 5.0,
        tc_e_trace: float = 25.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``Rmax`` learning rule. See ``MCC_LearningRule`` for the arguments
        of every rule. Of the learning rates only the first is used.

        :param connection: A ``MulticompartmentConnection`` from a layer with additive
            spike traces to ``SRM0Nodes``.
        :param tc_c: Time constant :math:`\\tau_c`, which goes from policy gradient to
            Hebbian learning: ``0`` is the strict policy gradient, ``float("inf")`` is
            naive Hebbian.
        :param tc_e_trace: Time constant :math:`\\tau_e` of the eligibility trace.
        """
        super().__init__(connection, *args, **kwargs)

        assert (
            self.source.traces and self.source.traces_additive
        ), "Pre-synaptic nodes must use additive spike traces."
        assert isinstance(
            self.target, SRM0Nodes
        ), "Rmax needs stochastically firing neurons, use SRM0Nodes."
        self.tc_c = _read_constant("tc_c", tc_c, zero=True)
        self.tc_e_trace = _read_constant("tc_e_trace", tc_e_trace)
        connection.keep_delivered_trace = True
        self._warn_of_unequal_kernels()

    def _warn_of_unequal_kernels(self) -> None:
        # Every source neuron may reach every target neuron, so all must have one value.
        trace, voltage = (
            tc.detach().float().cpu()
            for tc in (self.source.tc_trace, self.target.tc_decay)
        )
        if min(trace.min(), voltage.min()) == max(trace.max(), voltage.max()):
            return

        def show(tc):
            few, many = f"{tc.min().item():g}", f"{tc.max().item():g}"
            return few if few == many else f"{few} to {many}"

        warnings.warn(
            f"Rmax: tc_trace of the source layer is {show(trace)} and tc_decay of the "
            f"target layer is {show(voltage)}. The rule of Vasilaki et al. (2009) has one "
            "time constant for both, and with two the weight changes are not those of the "
            "paper. Set tc_trace of the source layer equal to tc_decay of the target layer."
        )

    def _update_constants(self) -> None:
        # What follows from dt and the time constants, computed again only when one of
        # them changes.
        constants = self.tc_c, self.tc_e_trace
        key, kept = (self.dt, self.feature_value.device), self._decay_key
        if (
            kept is None
            or kept[0] != key
            or not all(unchanged(tc, *was) for tc, was in zip(constants, kept[1]))
        ):
            self._decay_key = (key, [(tc, change_count(tc)) for tc in constants])
            # Worked out on the CPU, so that every device takes the same numbers.
            tc_c, tc_e_trace = (torch.as_tensor(tc).cpu() for tc in constants)
            ratio, decay = tc_c / self.dt, 1 - self.dt / tc_e_trace
            if (decay <= -1).any():
                raise ValueError(
                    f"tc_e_trace is at most half a time step ({self.dt:g} ms): the "
                    "eligibility trace would grow without limit"
                )
            self._hebbian = bool(ratio.isinf().any())
            self._ratio, self._decay = (
                c.to(key[1], torch.float32) if c.dim() else c.item()
                for c in (ratio, decay)
            )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``e = e * (1 - dt / tc_e_trace) + (s_post - p / (1 + tc_c / dt * p)) * x_pre`` with
        ``p`` the spike probability of the target neuron and ``x_pre`` the source trace of
        ``MulticompartmentConnection.delivered_trace``, then ``w += nu[0] * reward * e``:
        the reward of a step meets the trace that already holds this step.

        Keyword arguments:

        :param Union[float, torch.Tensor, np.ndarray] reward: Reward signal from
            reinforcement learning task.
            A per-sample reward has shape ``[batch, 1, 1]``. Any other tensor
            broadcasts to ``[batch, *weights]``: ``[target.n]`` rewards each target
            neuron by itself.
        """
        c, shape, f = self.connection, self.connection.topology, self.feature
        x_pre, p = c.delivered_trace(), c.post("s_prob")
        s = c.target.s.reshape(p.shape)  # not made float first: that costs a call
        stored = f.stored
        self._update_constants()
        if self._signal is None:
            reward = _read_reward(self, kwargs, len(x_pre))
        else:
            reward = _signal_as_reward(self)

        if p.is_cuda and not isinstance(self._ratio, torch.Tensor):
            below = torch.rsub(p, 1.0, alpha=-self._ratio)  # 1 + ratio * p in one call
        else:  # rounded twice, for the bits of ``learning.Rmax`` on a CPU
            below = (self._ratio * p).add_(1.0)
        if self._hebbian:  # inf * 0 is not a number; the limit is 0
            expected = (p / below).masked_fill_(p == 0, 0.0)
            post = torch.add(s, expected, alpha=-1.0)
        else:
            post = torch.addcdiv(s, p, below, value=-1.0)

        form = shape.param_shape if stored is None else f.entries.shape
        size, trace = (len(x_pre), *form), self.eligibility_trace
        if not self._same_entries() or trace is None or trace.shape != size:
            # The first step, another batch size, or other stored weights.
            with torch.inference_mode(False):  # it may outlive that mode
                trace = torch.zeros(size, device=x_pre.device)
            self.eligibility_trace = trace
        decay = self._decay
        if isinstance(decay, torch.Tensor):  # one per target neuron
            trace.mul_(decay)
            decay = 1.0
        shape.add_to_trace_(trace, decay, x_pre, post, stored)

        self._add_rewarded(reward, len(form))
        super().update(**kwargs)

    def _add_rewarded(self, reward, n_dims: int) -> None:
        # ``w += nu[0] * reward * trace``, reduced over the batch.
        w, trace = self.feature.entries, self.eligibility_trace
        rate = self.learning_rate(0)
        batched = isinstance(reward, torch.Tensor) and reward.dim() > n_dims
        several = batched and len(reward) > 1
        # The batch first and the factor inside the sum, so that at most one tensor of the
        # size of the weights is made. One sample on a CPU takes the plain order at the
        # end, which gives ``learning.Rmax`` bit for bit.
        if self.reduction in DEFAULT_REDUCTIONS and (len(trace) > 1 or trace.is_cuda):
            if not several:
                factor = rate * (reward[0] if batched else reward)
                total = trace[0] if len(trace) == 1 else trace.sum(0)
                if factor.dim() == 0 and factor.device.type == "cpu":
                    w.add_(total, alpha=factor.item())
                else:
                    w.add_(total * factor)
                return
            if one_per_sample(reward, n_dims):
                change = reward.view(1, -1).to(trace) @ trace.flatten(1)
                w.add_(change.view(trace.shape[1:]).mul_(rate))
                return
        change = self.connection.topology.rewarded(rate, reward, trace)
        w.add_(reduce_batch(self.reduction, change))
