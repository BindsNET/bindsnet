import inspect
import math
import warnings
import weakref
from abc import ABC, abstractmethod
from functools import partial
from numbers import Integral, Number
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .._deprecation import REMOVED, announce
from ..network.nodes import SRM0Nodes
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
    positive = _bounds = _limits_seen = _held = None
    name = "value"

    def __init__(self, value, range) -> None:
        self.value, self.range = value, range


def _cut(x, shape: tuple, i: torch.Tensor, columns: bool):
    # The rows ``i`` of ``x``, which has or broadcasts to the form of the weights, or its
    # columns ``i``, transposed. A number stays.
    if not getattr(x, "ndim", 0):
        return x
    x = x.expand(shape)
    if not columns:
        return x.index_select(0, i)
    # ``index_select`` uses one thread for columns, ``x.t()[i]`` all, but needs up to 4
    # times as much work if the number of targets is a power of two.
    return x.index_select(1, i).t() if torch.get_num_threads() <= 2 else x.t()[i]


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
        signal=None,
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
        :param signal: Reserved for a layer that modulates the rule.
        :param signal_var: Reserved: the variable of ``signal`` to read.
        """
        self._refuse_old_name()
        if signal is not None:
            raise NotImplementedError("a layer as a learning signal is not built yet")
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
        self.nu = [0.2, 0.1] if nu is None else nu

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

    # Bounds of a rule that was built without a feature and without a range.
    _default_range = (-1, +1)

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
        factor = torch.as_tensor(factor, dtype=torch.float)
        if factor.shape not in ((), (1,), (2,)) or not factor.isfinite().all():
            raise ValueError(
                "scale_learning_rates takes one number, or a pair (pre, post), not "
                f"{factor.tolist()}"
            )
        nu = self._nu
        if self._nu_given is None:
            self._nu_given = nu
        factor = factor.expand(2).to(nu.device)
        self._nu = nu * factor.view(2, *[1] * (nu.dim() - 1))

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

    # One sample and few spikes in a large dense layer on a CPU: most weights keep their
    # value, and a step costs what it takes to pass through all of them. So it is made on
    # the rows and columns of the neurons that spiked, from so many weights per thread on,
    # if these are at most this part of all, divided by the square root of the number of
    # threads. A column counts twice: its weights lie far apart in memory. Measured with 1
    # to 24 threads and up to 10^8 weights.
    _few_from = 2**19
    _few_part = 0.06

    _stepped = False  # see update

    def _huge(self) -> bool:
        weights = self.feature.value.numel()
        return weights >= self._few_from * torch.get_num_threads()

    def _step_if_few(
        self, by_source, by_target, rates, sign=1.0, rooms=(None, None), order=(0, 1)
    ) -> bool:
        # The step ``w += rate * pre^T post * room``, summed over two sides, of a rule that
        # changes a weight only if its source neuron spiked (``by_source``) or its target
        # neuron (``by_target``): on the weights of those neurons alone, if that is faster.
        # False, and nothing done, if not. ``update`` of this class ends the step.
        # A side is its ``(pre, post)``, or None if its rate is 0; ``sign`` belongs to the
        # first. ``room(weights, part)`` is a factor from before the step, where
        # ``part(x)`` cuts a limit to these weights. ``order`` is the one in which the rule
        # adds the two sides, for the last digits.
        if not self._huge():
            return False
        w, sides = self.feature.value, (by_source, by_target)
        neurons = self._few(w, sides, rates)
        if neurons is None:
            return False
        self._step_of_few(w, neurons, sides, rates, (sign, 1.0), rooms, order)
        return True

    def _few(self, w, sides, rates) -> Optional[tuple]:
        # The source and the target neurons that spiked, if ``_step_of_few`` can do the
        # step and is the faster way, else None. What refuses most often is asked first:
        # after a step on the whole matrix every question costs some microseconds.
        if not w.is_cpu or w.dim() != 2:  # a sparse weight has a third, for the copies
            return None
        left = self._few_part * w.numel() / math.sqrt(torch.get_num_threads())
        costs, activity = (w.size(1), 2 * w.size(0)), []
        for i, side in enumerate(sides):
            if side is None:
                continue
            if side[0].size(0) != 1 or side[1].size(0) != 1:
                return None
            left -= side[i].count_nonzero().item() * costs[i]
            if left < 0:
                return None
            activity += side
        if (
            w.dtype != torch.float32
            or w is not self.feature.entries
            or w.is_inference()  # torch writes into its columns only in that mode
            or any(getattr(rate, "ndim", 0) for rate in rates)
            or self.decay != 1.0
            or self.average_update
            or self.reduction not in DEFAULT_REDUCTIONS
            or type(self.connection.topology) is not Dense
            or getattr(self.add, "__func__", None) is not MCC_LearningRule.add
            or not self._plain(w, *self.feature.range, *activity)
        ):
            return None
        return tuple(
            None if side is None else side[i].nonzero()[:, 1]
            for i, side in enumerate(sides)
        )

    def _step_of_few(self, w, neurons, sides, rates, signs, rooms, order) -> None:
        low, high = self.feature.bounds
        limited = low is not None or high is not None
        inside = limited and self._limits_hold(w)

        terms, new = {}, [None, None]
        for columns, i in enumerate(neurons):
            if i is None or not len(i):
                continue
            # The columns get the change by source spikes too, so they are right where
            # both spiked, and are written last.
            pre, post = sides[columns]
            terms[columns] = pre, post * rates[columns], signs[columns], rooms[columns]
            part = partial(_cut, shape=w.shape, i=i, columns=columns)
            weights, change = part(w), None
            for pre, post, sign, room in [terms[k] for k in order if k in terms]:
                a, b = (post, pre) if columns else (pre, post)
                a = a.index_select(1, i).t()
                if room is None:
                    weights.addmm_(a, b, alpha=sign)
                    continue
                x = torch.mm(a, b).mul_(room(weights, part)).mul_(sign)
                change = x if change is None else change.add_(x)
            if change is not None:
                weights.add_(change)
            if inside:
                weights.clamp_(part(low), part(high))
            new[columns] = weights
        if new[0] is not None:
            w.index_copy_(0, neurons[0], new[0])
        if new[1] is not None:
            w.t()[neurons[1]] = new[1]
        self._stepped = True
        if inside:
            self._hold_limits(w)

    def _limits_hold(self, w) -> bool:
        # Whether the last step left every weight within these very limits, and nothing has
        # changed since. Not believed of a rule, a feature or a bare tensor of one's own:
        # what is written past torch (``value.data``) is not counted.
        f, held = self.feature, self.feature._held
        return (
            held is not None
            and held[2] is not None
            and held[2] is f._bounds
            and unchanged(w, *held[:2])
            and type(self).__module__ == __name__
            and type(f).__module__ == AbstractFeature.__module__
        )

    def _hold_limits(self, w) -> None:
        # At the end of a step. The bounds hold a mask too: see ``Weight.compute``.
        f = self.feature
        f._held = w, change_count(w), f._bounds

    def _pairs(self, rates) -> list:
        # The two sides of pair STDP, ``(source spikes, target trace)`` and ``(source
        # trace, target spikes)``: None where the rate is 0.
        c, names = self.connection, (("s", "x"), ("x", "s"))
        return [
            (c.pre(a), c.post(b)) if self._on(i, rates[i]) else None
            for i, (a, b) in enumerate(names)
        ]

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
        w, few = self.feature.entries, self._stepped
        self._stepped = False
        if self.decay != 1.0:
            w.mul_(self.decay)
        low, high = self.feature.bounds
        if low is not None or high is not None:
            if not (few and self._limits_hold(w)):
                w.clamp_(low, high)
                self._hold_limits(w)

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
        for name in ("_decay_key", "_nu_used", "_checked_ends", "_kept_for"):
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
    """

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

    def update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += -nu[0] * s_pre x_post + nu[1] * x_pre s_post``.
        """
        rates = self.nu.unbind()
        down, up = self._pairs(rates)
        if not self._step_if_few(down, up, rates, -1.0):
            if down is not None:
                self.add(*down, rates[0], -1.0, "_pre")
            if up is not None:
                self.add(*up, rates[1], 1.0, "_post")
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
        rates = self.learning_rate(0), self.learning_rate(1)
        sides = self._pairs(rates)
        rooms = lambda w, part: w - part(low), lambda w, part: part(high) - w
        if self._step_if_few(*sides, rates, -1.0, rooms):
            super().update(**kwargs)
            return
        if stored is not None:
            form = f.value.shape[1:]
            low, high = (
                x.expand(form)[stored] if isinstance(x, torch.Tensor) else x
                for x in (low, high)
            )
        if self._large_dense(w) and self._step_in_kept_memory(
            w, (low, high), rates, sides
        ):
            super().update(**kwargs)
            return
        self._kept = down = up = None
        if sides[0] is not None:
            corr = c.topology.corr_sum(*sides[0], self.reduction, stored)
            down = _times(corr.mul_(rates[0]), w - low)
        if sides[1] is not None:
            corr = c.topology.corr_sum(*sides[1], self.reduction, stored)
            up = _times(corr.mul_(rates[1]), high - w)
        if up is not None and down is not None:
            w.add_(up.sub_(down))
        elif up is not None:
            w.add_(up)
        elif down is not None:
            w.sub_(down)
        super().update(**kwargs)

    def _step_in_kept_memory(self, w, ends, rates, sides) -> bool:
        # The step of ``update`` where ``_large_dense``. False, and nothing done, where kept
        # memory cannot be used.
        c = self.connection
        traces = [x for side in sides if side is not None for x in side]
        if not self._plain(w, *ends, *rates, *traces):
            return False
        # Both terms are subtracted: the one that raises a weight has the sign of
        # ``w - w_max``. So the room to either end is made in one operation.
        terms = []
        for i, name in enumerate(("down", "up")):
            if sides[i] is not None:
                pre, post = sides[i]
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
        down, up = (c.pre("s"), c.post("x")), (c.pre("x"), c.post("s"))
        if positive is None and self._step_if_few(down, up, self.nu):
            super().update(**kwargs)
            return
        if positive is not None:
            self.feature.entries.abs_()
        try:
            self.add(*down, self.nu[0], 1.0)
            self.add(*up, self.nu[1], 1.0)
        finally:
            if positive is not None:
                self.feature.entries.mul_(positive * 2.0 - 1.0)
        super().update(**kwargs)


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
        rate, high, c = self.learning_rate(1), self.max, self.connection

        def room(w, part):
            x = part(high) - w
            return x if self.mu == 1.0 else x.clamp_(min=0.0).pow_(self.mu)

        if self._on(1, rate):
            pre, post = c.pre("x") - self.x_tar, c.post("s")
            sides, rates = (None, (pre, post)), (None, rate)
            if not self._step_if_few(*sides, rates, rooms=(None, room)):
                self._add_change(rate, pre, post)
        super().update(**kwargs)

    def _few(self, w, *args) -> Optional[tuple]:
        # With one thread ``_step_of_large`` too works on the columns of the neurons that
        # spiked, with less work. So only the limits can be saved.
        if torch.get_num_threads() == 1 and not self._limits_hold(w):
            return None
        return super()._few(w, *args)

    def _add_change(self, rate, pre, post) -> None:
        f, w, high = self.feature, self.feature.entries, self.max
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

    def _past(self) -> tuple:
        # What the eligibility of the last step is made from, in the order of
        # ``Topology.eligibility``.
        return self.p_plus, self._prev_target_s, self._prev_source_s, self.p_minus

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
        reward = _read_reward(self, kwargs, s_pre.size(0))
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
        if self._step_of_reward(rate, reward):
            pass
        elif self.average_update:
            if self._prev_target_s is None:
                form = c.topology.param_shape if f.stored is None else f.entries.shape
                change = s_pre.new_zeros(form)
            else:
                change = c.topology.rewarded_sum(
                    self._past(), reward, self.reduction, f.stored
                )
            self._add_averaged(change, rate=rate)
        elif self._prev_target_s is not None and rate.dim():
            change = c.topology.rewarded_sum(
                self._past(), reward, self.reduction, f.stored
            )
            f.entries.add_(rate * change)
        elif self._prev_target_s is not None:
            c.topology.add_rewarded_(
                f.entries, self._past(), rate, reward, self.reduction, f.stored
            )

        if not self.zero_lag:
            self._remember(s_pre, s_post, kwargs)
        super().update(**kwargs)

    def _step_of_reward(self, rate, reward) -> bool:
        # ``_step_if_few`` for the spikes that the reward meets. Not for a factor above 1:
        # see ``Dense.add_rewarded_``.
        if (
            not self._huge()
            or self._prev_target_s is None
            or rate.dim()
            or isinstance(reward, torch.Tensor)
            or not abs(factor := float(rate) * reward) <= 1.0
        ):
            return False
        p_plus, s_post, s_pre, p_minus = self._past()
        down, up = (s_pre, p_minus), (p_plus, s_post)
        if not factor:
            down = up = None
        return self._step_if_few(down, up, (factor, factor), order=(1, 0))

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
        reward = _read_reward(self, kwargs, len(s_pre))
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
        reward = _read_reward(self, kwargs, len(x_pre))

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
