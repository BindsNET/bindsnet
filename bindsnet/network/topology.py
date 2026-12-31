import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import device
from torch.nn import Module, Parameter
from torch.nn.modules.utils import _pair, _triple

from bindsnet._deprecation import warn_if_old
from bindsnet.network.nodes import Nodes
from bindsnet.network.shapes import (
    Dense,
    MCC_Connection,
    MCC_Conv1dConnection,
    MCC_Conv2dConnection,
    MCC_Conv3dConnection,
    MCC_LocalConnection,
    MCC_LocalConnection1D,
    MCC_LocalConnection2D,
    MCC_LocalConnection3D,
    MCC_MaxPool1dConnection,
    MCC_MaxPool2dConnection,
    MCC_MaxPool3dConnection,
    MCC_MeanFieldConnection,
    MCC_SparseConnection,
    Topology,
)
from bindsnet.network.shapes.base import (
    _BuildOption,
    _check_fit,
    _read_tensor,
    _without_zeros,
    change_count,
    mean_per_sample,
    spread,
)
from bindsnet.network.shapes.dense import _DenseArrivals
from bindsnet.utils import im2col_indices


def _load_window(module, state_dict, prefix, name):
    # language=rst
    """
    Match ``module``'s spike-window buffer ``name`` (created on the first step) to
    a state dict about to be loaded: adopt a saved window, or drop one the saved
    state did not have, so ``load_state_dict`` restores the window exactly.
    """
    key = prefix + name
    if key in state_dict:
        if (
            getattr(module, name) is None
            or getattr(module, name).shape != state_dict[key].shape
        ):
            window = torch.empty_like(state_dict[key], device=module.source.s.device)
            setattr(module, name, window)
    else:
        setattr(module, name, None)


class AbstractConnection(ABC, Module):
    # language=rst
    """
    Abstract base method for connections between ``Nodes``.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. For a connection of your own, make a subclass of a shape in
        ``bindsnet.network.shapes``; see :ref:`guide_moving`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for abstract base class for connection objects.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization.
        :param Union[bool, torch.Tensor] Dales_rule: Whether to enforce Dale's rule. input is boolean tensor in weight shape
            where True means force zero or positive values and False means force zero or negative values.
        """
        super().__init__()
        warn_if_old(self)

        assert isinstance(source, Nodes), "Source is not a Nodes object"
        assert isinstance(target, Nodes), "Target is not a Nodes object"

        self.source = source
        self.target = target

        # self.nu = nu
        self.weight_decay = weight_decay
        self.reduction = reduction

        from ..learning import NoOp

        self.update_rule = kwargs.get("update_rule", None)

        # The bounds live on the device of given weights: subclasses clamp w against
        # them in their constructors, and a GPU w with CPU bounds raised a device
        # mismatch. Without w the weights start on the CPU, and so do the bounds.
        w_given = kwargs.get("w", None)
        bound_device = w_given.device if isinstance(w_given, torch.Tensor) else None

        # Float32 necessary for comparisons with +/-inf
        self.wmin = Parameter(
            torch.as_tensor(
                kwargs.get("wmin", -np.inf), dtype=torch.float32, device=bound_device
            ),
            requires_grad=False,
        )
        self.wmax = Parameter(
            torch.as_tensor(
                kwargs.get("wmax", np.inf), dtype=torch.float32, device=bound_device
            ),
            requires_grad=False,
        )
        self.norm = kwargs.get("norm", None)
        self.decay = kwargs.get("decay", None)

        if self.update_rule is None:
            self.update_rule = NoOp

        self.update_rule = self.update_rule(
            connection=self,
            nu=nu,
            reduction=reduction,
            weight_decay=weight_decay,
            **kwargs,
        )

        self.Dales_rule = kwargs.get("Dales_rule", None)
        if self.Dales_rule is not None:
            self.Dales_rule = Parameter(
                torch.as_tensor(self.Dales_rule, dtype=torch.bool), requires_grad=False
            )

    @abstractmethod
    def compute(self, s: torch.Tensor) -> None:
        # language=rst
        """
        Compute pre-activations of downstream neurons given spikes of upstream neurons.

        :param s: Incoming spikes.
        """

    @abstractmethod
    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.

        Keyword arguments:

        :param bool learning: Whether to allow connection updates.
        :param BoolTensor mask: Boolean mask determining which weights to clamp to zero.
        """
        learning = kwargs.get("learning", True)

        if learning:
            self.update_rule.update(**kwargs)

        mask = kwargs.get("mask", None)
        if mask is not None:
            if self.w.is_sparse:
                raise Exception("Mask isn't supported for SparseConnection")
            self.w.masked_fill_(mask, 0)

        if self.Dales_rule is not None:
            if self.w.is_sparse:
                raise Exception("Dales_rule isn't supported for SparseConnection")
            # weight that are negative and should be positive are set to 0
            self.w[self.w < 0 * self.Dales_rule.to(torch.float)] = 0
            # weight that are positive and should be negative are set to 0
            self.w[self.w > 0 * 1 - self.Dales_rule.to(torch.float)] = 0

    @abstractmethod
    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection. Subclasses call this, which
        resets the learning rule's state carried across time steps.
        """
        reset = getattr(self.update_rule, "reset_state_variables", None)
        if reset is not None:
            reset()

    @staticmethod
    def cast_dtype_if_needed(w, w_dtype):
        if w.dtype != w_dtype:
            warnings.warn(
                f"Provided w has data type {w.dtype} but parameter w_dtype is {w_dtype}"
            )
            return w.to(dtype=w_dtype)
        else:
            return w


@contextmanager
def _or_as_before(*things):
    # If what runs inside raises, the attributes of ``things`` are what they were.
    before = [dict(vars(x)) for x in things]
    try:
        yield
    except Exception:
        for x, attributes in zip(things, before, strict=True):
            vars(x).clear()
            vars(x).update(attributes)
        raise


class AbstractMulticompartmentConnection(ABC, Module):
    # language=rst
    """
    Abstract base method for connections between ``Nodes``.
    """

    # Whether the network learns in the present run, for an ``Updating`` sub-feature.
    _learning = True

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        device: device,
        pipeline: list = None,
        topology: Optional[Topology] = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for abstract base class for connection objects.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param device: The device which the connection will run on
        :param pipeline: An ordered list of topology features to be used on the connection
        :param topology: The shape of the connection; :code:`None` means ``Dense()``. A
            shape belongs to one connection.
        """

        super().__init__()

        #### General Assertions ####
        assert isinstance(source, Nodes), "Source is not a Nodes object"
        assert isinstance(target, Nodes), "Target is not a Nodes object"

        if not (device is None or isinstance(device, (str, int, torch.device))):
            raise TypeError(
                f"device takes a torch.device or its name, not a {type(device).__name__}; "
                "the features are the next argument, pipeline"
            )
        if not (topology is None or isinstance(topology, Topology)):
            raise TypeError(
                "topology takes a shape of bindsnet.network.shapes, such as Dense(), "
                f"not {topology!r:.60}"
            )
        # A tuple becomes a list, so that the pipeline can be changed later.
        pipeline = [] if pipeline is None else pipeline
        pipeline = list(pipeline) if isinstance(pipeline, tuple) else pipeline
        if not isinstance(pipeline, Iterable) or not all(
            hasattr(f, "prime_feature") for f in pipeline
        ):
            raise TypeError(f"pipeline takes a list of features, not {pipeline!r:.60}")

        #### Assign class variables ####
        self.source = source
        self.target = target
        self.device = device
        self.topology = Dense() if topology is None else topology
        if self.topology.connected:
            raise ValueError(
                "a shape belongs to one connection: make a new one for each"
            )
        self.pipeline = pipeline  # <- *Ordered* executables for features

        # Initialize feature index & prime
        self.feature_index = (
            {}
        )  # <- *Unordered* and named set of references for features
        with _or_as_before(self.topology, *self.pipeline):
            self.topology.bind(source, target)
            for feature in self.pipeline:
                self.feature_index[feature.name] = feature
                feature.prime_feature(connection=self, device=self.device, **kwargs)
            self._check_pipeline()
            self.topology.connected = True
        self._warn_of_unread(kwargs)

    def _warn_of_unread(self, options: dict) -> None:
        # Options of the connection go to the rule of every feature.
        from ..learning.MCC_learning import _unread_options

        unread = set(options)
        for f in self.pipeline:
            rule = getattr(f, "learning_rule", None)
            if rule is not None:  # a sub-feature has none
                unread.intersection_update(_unread_options(type(rule), unread))
        if unread:
            warnings.warn(
                f"{type(self).__name__}: {sorted(unread)} is an option of neither the "
                "connection nor its learning rules, and has no effect"
            )

    def _check_pipeline(self) -> None:
        # language=rst
        """
        A sub-feature (``Normalization``, ``Updating``) runs a method of its parent
        feature, which must be primed as an entry of the same pipeline. An offset given
        once per target cannot be multiplied, because a factor differs per source. A
        feature that a step changes, by learning or by ``decay``, has one place, or it
        would change more than once per step.
        """
        from ..learning.MCC_learning import Rmax

        self._find_delay()
        per_target = None
        for i, f in enumerate(self.pipeline):
            how = getattr(f, "_rewrites", None)
            if how and any(f is g for g in self.pipeline[:i]):
                raise ValueError(
                    f"feature {f.name!r} {how}, and is in a pipeline twice"
                )
            if getattr(f, "per_target", False):
                per_target = f
            elif per_target is not None and getattr(f, "op", None) == "mul":
                raise ValueError(
                    f"feature {f.name!r} would multiply {per_target.name!r}, which has "
                    "one value per target neuron: put it before, or give the bias one "
                    "value per synapse"
                )
            parent = getattr(f, "parent", None)
            if parent is not None and not any(parent is g for g in self.pipeline):
                raise ValueError(
                    f"sub-feature {f.name!r}: its parent feature {parent.name!r} "
                    "must be in the same pipeline"
                )
        rules = [getattr(f, "learning_rule", None) for f in self.pipeline]
        reward = any(isinstance(rule, Rmax) for rule in rules)
        for f in self.pipeline:
            if reward and getattr(f, "op", None) == "spikes" and f is not self._delay:
                warnings.warn(
                    f"feature {f.name!r}: Rmax no longer follows the reward gradient. It "
                    "holds the derivative of the voltage by the weight (Vasilaki et al. "
                    "2009, eq. 8). With this feature that is in proportion to what each "
                    "spike released, and the rule reads the plain spikes"
                )

    _delay = None  # the ``Delay`` of the pipeline
    _searched = None  # the pipeline it was looked for in

    def _has_each_synapse(self) -> bool:
        # Whether a delay per synapse is or was there: its needs are checked at every step
        # that works out the features anew, for a feature may have changed.
        late = self._delay is not None and self._delay.per_synapse
        return late or isinstance(self.topology, _DenseArrivals)

    def _find_delay(self) -> None:
        self.__dict__["_searched"] = None  # also if this raises
        delays = [f for f in self.pipeline if getattr(f, "_moves", False)]
        if len(delays) > 1:
            raise ValueError(
                f"features {delays[0].name!r} and {delays[1].name!r}: a connection has "
                "one Delay; add the two times"
            )
        delay, before = delays[0] if delays else None, self._delay
        # Past ``Module.__setattr__``, which takes ten times as long.
        self.__dict__["_delay"] = delay
        # With a delay per synapse the source side has another form, and so the shape.
        late = isinstance(self.topology, _DenseArrivals)
        if delay is not None and delay.per_synapse:
            delay.check_pipeline(self.pipeline)
            if not late:
                self.topology.connected = True
                self.topology = _DenseArrivals(self.topology)
            if not late or delay is not before:
                delay._held = None  # so that the shape gets these delays
        elif late:
            shape = self.topology
            shape.plain.sparse_compute = shape.sparse_compute
            self.topology = shape.plain
            self._new_source_size(shape.length * self.source.n, self.source.n)
        self.__dict__["_searched"] = self.pipeline[:]

    def _new_source_size(self, before: int, now: int) -> None:
        # A rule that keeps one value per entry of ``pre``, ``[batch, entries]``, starts
        # anew when their number changes. (What it keeps per weight has another form.)
        shape = self.topology.param_shape
        for f in self.pipeline if before != now else ():
            rule = getattr(f, "learning_rule", None)
            state = {k: getattr(rule, k, None) for k in getattr(rule, "state", ())}
            kept = [tuple(x.shape) for x in state.values() if torch.is_tensor(x)]
            if any(len(k) == 2 and k[1] == before and k != shape for k in kept):
                for name, x in state.items():
                    empty = None if x is None or torch.is_tensor(x) else type(x)(0)
                    setattr(rule, name, empty)

    @abstractmethod
    def compute(self, s: torch.Tensor) -> None:
        # language=rst
        """
        Compute pre-activations of downstream neurons given spikes of upstream neurons.

        :param s: Incoming spikes.
        """
        pass

    @abstractmethod
    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.

        Keyword arguments:

        :param bool learning: Whether to allow connection updates.
        """
        pass

    @abstractmethod
    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        pass

    def append_pipeline(self, feature) -> None:
        # language=rst
        """
        Append a feature to the pipeline
        """
        self.insert_pipeline(feature, len(self.pipeline))

    def insert_pipeline(self, feature, index) -> None:
        # language=rst
        """
        insert a feature into the pipeline

        :param index: Index for where to insert the feature
        """
        before = self.pipeline[:]
        self._fold_cache = None
        self.pipeline.insert(index, feature)
        try:
            with _or_as_before(self, feature):
                feature.prime_feature(connection=self, device=self.device)
                self._check_pipeline()
        except Exception:
            self.pipeline[:] = before
            raise
        self.feature_index[feature.name] = feature

    def remove_pipeline(self, feature) -> None:
        # language=rst
        """
        remove a feature frome the pipeline

        :param feature: feature to be removed
        """
        self._fold_cache = None
        self.pipeline.remove(feature)
        self.feature_index.pop(feature.name, None)
        # Another feature may have the same name.
        self.feature_index.update((f.name, f) for f in self.pipeline)
        self._find_delay()

    def _apply(self, fn, recurse=True):
        # language=rst
        """
        Relocate pipeline features (and their learning rules) along with the connection
        on ``.to()`` / ``.cuda()`` / ``.cpu()``.

        Feature tensors (e.g. ``Weight.value``), the per-feature learning-rule state and
        the tensors of the shape live on non-``Module`` objects, so they are not moved
        by ``torch.nn.Module._apply``. Without this, ``network.to(device)`` leaves them
        on their original device and ``compute``/``update`` raise a cpu/cuda device
        mismatch. The feature value is moved in place (via ``.data``), so whoever holds
        it keeps the same tensor. Two learning rates stay on the CPU, where reading them
        costs no sync; one per weight move with the weights. With ``.double()`` or
        ``.half()`` the tensors of a rule and of the shape keep their type: both read the
        layers in ``float32``, whatever the type of the weights.
        """
        super()._apply(fn, recurse)
        # For a feature that is added later.
        self.device = fn(torch.empty(0, device=self.device)).device
        for feature in self.pipeline:
            value = getattr(feature, "value", None)
            if isinstance(value, torch.Tensor):
                new = fn(value.data)
                if getattr(feature, "_moves", False):  # times in ms, not weights
                    new = value.data.to(new.device)
                _write_data(value, new)
                self.device = value.device
            keep = bool(getattr(feature, "_per_sample", ()))
            _move_tensors(feature, fn, skip=("value",), keep_type=keep)
            bounds = getattr(feature, "range", None)
            if bounds is not None:
                feature.range = [
                    fn(r) if isinstance(r, torch.Tensor) else r for r in bounds
                ]
                feature._bounds = feature._held = feature._places = None
            rule = getattr(feature, "learning_rule", None)
            if rule is not None:
                _move_tensors(rule, fn, skip=("_nu",), keep_type=True)
                if hasattr(rule, "_nu"):  # also from where a file may have put it
                    rule._nu = rule._place_rates(rule._nu)
        _move_tensors(self.topology, fn, keep_type=True)
        return self


def _move_tensors(owner, fn, skip=(), keep_type=False) -> None:
    def moved(x, keep_type):
        new = fn(x)
        return x.to(new.device) if keep_type and new.dtype != x.dtype else new

    for attr, val in list(vars(owner).items()):
        if attr in skip:
            continue
        if isinstance(val, torch.Tensor):
            setattr(owner, attr, moved(val, keep_type))
        elif isinstance(val, Module):  # a small network inside a feature
            for x in (*val.parameters(), *val.buffers()):
                x.data = moved(x.data, True)


def _write_data(tensor: torch.Tensor, data: torch.Tensor) -> None:
    # Through ``.data`` a tensor can change its device, type or sparse pattern and stay
    # the same object. Torch does not count such a write; the fold cache must see it.
    tensor.data = data
    if change_count(tensor) is not None:
        torch.autograd.graph.increment_version(tensor)


def _matrix(value: torch.Tensor) -> torch.Tensor:
    # The ``[source, target]`` matrix over the numbers of a sparse value that is stored
    # once for the batch, ``[1, source, target]``.
    return torch.sparse_coo_tensor(
        value._indices()[1:],
        value._values(),
        value.shape[1:],
        check_invariants=False,
        is_coalesced=True,
    )


def _fold_sparse(op: str, x, factor, name: str):
    # ``x * factor`` or ``x + factor``, where the full matrix is too large to be made.
    sparse = [isinstance(z, torch.Tensor) and z.is_sparse for z in (x, factor)]
    if all(sparse) and x.dim() != factor.dim():
        # Torch does not spread a sparse matrix over the samples.
        n = max(z.size(0) for z in (x, factor) if z.dim() == 3)
        x, factor = (z if z.dim() == 3 else torch.stack([z] * n) for z in (x, factor))
    if op == "mul":
        return x * factor
    if any(sparse) and not all(sparse):
        raise ValueError(
            f"feature {name!r}: between this many neurons, values that are added at "
            "every synapse have to be all sparse, or none of them"
        )
    return x + factor


class _ReadOnly(torch.Tensor):
    # What ``conn.w`` returns for a sparse weight. The feature holds it in another form,
    # so what is written into this tensor would be lost, or missed by the cache: that is
    # an error. ``conn.w *= 2`` assigns.

    @classmethod
    def of(cls, x: torch.Tensor, connection, value: torch.Tensor) -> torch.Tensor:
        # (``as_subclass`` does not take a sparse tensor.)
        x = torch.Tensor._make_subclass(cls, x)
        x._connection, x._whole = connection, value
        return x

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name, kwargs = func.__name__, kwargs or {}
        x = kwargs.get("out", args[0] if args else None)
        if isinstance(x, cls):
            in_place = name[-1] == "_" != name[-2] or name in ("__set__", "__setitem__")
            if in_place or "out" in kwargs:
                raise RuntimeError(
                    "conn.w only shows the numbers of a sparse weight, and a write into "
                    "it would be lost: assign with conn.w = ..., or take conn.w.clone()"
                )
            if name == "detach" or func == torch.Tensor.data.__get__:
                return x
            if name in ("_values", "values"):
                return x._whole._values()  # the weights themselves
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    def __deepcopy__(self, memo):
        return self.clone()

    def __reduce_ex__(self, protocol):
        return self.clone().__reduce_ex__(protocol)


def _assigning(op):
    def write(self, other):
        self._connection.w = op(self, other)
        return self._connection.w

    return write


for _op in "add sub mul truediv floordiv mod pow".split():
    setattr(_ReadOnly, f"__i{_op}__", _assigning(getattr(torch.Tensor, f"__{_op}__")))


class Connection(AbstractConnection):
    # language=rst
    """
    Specifies synapses between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_Connection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a :code:`Connection` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """
        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        w = kwargs.get("w", None)
        if w is None:
            if (self.wmin == -np.inf).any() or (self.wmax == np.inf).any():
                w = torch.clamp(torch.rand(source.n, target.n), self.wmin, self.wmax)
            else:
                w = self.wmin + torch.rand(source.n, target.n) * (self.wmax - self.wmin)
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
                w = torch.as_tensor(w)
                w = w.to_dense() if w.is_sparse else w  # no sparse clamp in torch
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)

        self.w = Parameter(w, requires_grad=False)

        b = kwargs.get("b", None)
        if b is not None:
            self.b = Parameter(b, requires_grad=False)
        else:
            self.b = None

        # Window of recent input spikes for CSRM targets (see compute_window).
        self.register_buffer("s_w", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _load_window(self, state_dict, prefix, "s_w")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute pre-activations given spikes using connection weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
                 decaying spike activation).
        """
        # Compute multiplication of spike activations by weights and add bias.
        if self.b is None:
            post = s.view(s.size(0), -1).float() @ self.w
        else:
            post = s.view(s.size(0), -1).float() @ self.w + self.b
        return post.view(s.size(0), *self.target.shape)

    def compute_window(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Post-synaptic input for CSRM targets: the last ``target.res_window_size``
        input spike vectors, each multiplied by the *current* weights, shape
        ``[batch, window, *target.shape]``. (``MulticompartmentConnection`` keeps its
        past outputs instead, so the two differ once the weights learn.)

        :param s: Incoming spikes, shape ``[batch, *source.shape]``.
        """

        if self.s_w is None or self.s_w.size(0) != s.size(0):
            # Construct a matrix of shape batch size * window size * dimension of layer
            self.s_w = torch.zeros(
                self.target.batch_size,
                self.target.res_window_size,
                *self.source.shape,
                device=s.device,
            )

        # Add the spike vector into the first in first out matrix of windowed (res) spike trains
        self.s_w = torch.cat((self.s_w[:, 1:, :], s[:, None, :]), 1)

        # Compute multiplication of spike activations by weights and add bias.
        if self.b is None:
            post = (
                self.s_w.view(self.s_w.size(0), self.s_w.size(1), -1).float() @ self.w
            )
        else:
            post = (
                self.s_w.view(self.s_w.size(0), self.s_w.size(1), -1).float() @ self.w
                + self.b
            )

        return post.view(
            self.s_w.size(0), self.target.res_window_size, *self.target.shape
        )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize weights so each target neuron has sum of connection weights equal to
        ``self.norm``.
        """
        if self.norm is not None:
            w_abs_sum = self.w.abs().sum(0).unsqueeze(0)
            w_abs_sum[w_abs_sum == 0] = 1.0
            self.w *= self.norm / w_abs_sum

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()
        self.s_w = None


class _Fold:
    # language=rst
    """
    The features of a pipeline combined, for one step or more: effective weights ``a``,
    offset per target, and what to run after the output is computed.
    """

    __slots__ = (
        "a",  # effective weights; with ``averaged``, what each target gets of a mean
        "bias",  # offset given once per target, applied by the shape
        "offset",  # offset per target from values per weight, added to the output
        "averaged",  # whether the spikes of a sample are replaced by their mean
        "deferred",  # called after the output is computed
        "on_spikes",  # the features that change the spikes before they meet ``a``
        # (feature, value, change count) of the constant features. The count is None for
        # what is not a tensor, and where ``a`` is the value itself.
        "made_from",
        "pipeline",  # the features themselves, to see an edit of the list by hand
        "may_learn",  # whether a learning step may change it
        "masked",  # the features with a mask
    )

    def fresh(self, pipeline: list) -> bool:
        # language=rst
        """
        Whether these are the features this was made from, and each still holds the same
        value. Torch counts the in-place changes of a tensor in ``_version``.
        """
        if self.pipeline != pipeline:
            return False
        for feature, value, version in self.made_from:
            if feature.value is not value:
                return False
            if version is not None and change_count(value) != version:
                return False
        for f in self.masked:
            if f._gets_gradient() or (self.a is f.value and not f._mask_holds()):
                return False
        return True


class MulticompartmentConnection(AbstractMulticompartmentConnection):
    # language=rst
    """
    Specifies synapses between one or two populations of neurons.
    """

    # Simulation time step, set by ``Network.add_connection``.
    dt = None

    # Set by the ``MCC_`` functions, see ``shapes.base.from_old_arguments``.
    _old_habits = False

    # Options of the older classes that go to the learning rule when a connection is built.
    # A subclass may use the names for something of its own.
    nu, reduction, weight_decay = (
        _BuildOption(
            name,
            lambda connection: type(connection) is MulticompartmentConnection,
            remedy,
            3,  # past ``__setattr__``
        )
        for name, remedy in (
            ("nu", "set update_rule.nu of the connection"),
            ("reduction", "set update_rule.reduction of the connection"),
            ("weight_decay", "build the connection with it"),
        )
    )

    # Whether ``compute`` keeps a copy of the source trace. A learning rule sets it that
    # reads :meth:`delivered_trace`.
    keep_delivered_trace = False
    _delivered = None

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        device: device,
        pipeline: list = None,
        manual_update: bool = False,
        traces: bool = False,
        sparse_compute: bool = False,
        topology: Optional[Topology] = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a :code:`Connection` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param device: The device the connection will be run on.
        :param list: Pipeline of features for the connection signals to be run through
        :param manual_update: Set to :code:`True` to disable automatic updates (applying learning rules) to connection features.
            False by default, updates called after each time step
        :param traces: Set to :code:`True` to record history of connection activity (for monitors)
        :param sparse_compute: Set to :code:`True` to read only the rows of the effective
            weight for source neurons that spiked. A win when few sources are active;
            on CUDA it is applied only for large connections
            (``source.n * target.n >= 4e6``), where the required device sync pays
            for itself. Ignored otherwise. Only for the ``Dense`` shape.
        :param topology: The shape of the connection, from ``bindsnet.network.shapes``;
            by default ``Dense()``, one weight for every pair of neurons.
        """

        if "enforce_polarity" in kwargs:
            raise TypeError(
                "enforce_polarity belongs to a feature, not to the connection: "
                "Weight(..., enforce_polarity=True)"
            )
        # The combined features of the last step, see _Fold.
        self._fold_cache = None
        super().__init__(source, target, device, pipeline, topology, **kwargs)
        if sparse_compute:
            self.sparse_compute = True
        self.traces = traces
        self.manual_update = manual_update
        if self.traces:
            self.activity = None

        # Windows for CSRM targets (see compute_window): recent outputs, or recent
        # input spikes.
        self.register_buffer("out_w", None)
        self.register_buffer("s_w", None)

    ### What learning rules read ###

    def pre(self, var: str) -> torch.Tensor:
        # language=rst
        """
        Variable ``var`` of the source layer (``"s"``, ``"x"``, ...), one row per sample,
        in the form in which the shape's ``corr`` takes it. Behind a ``Delay`` it is that
        of the spikes that arrive, for ``"s"`` and ``"x"``.
        """
        if self._delay is not None:
            return self.topology.layout(self._delay.arrived(var, self.source))
        return self.topology.layout(getattr(self.source, var))

    def post(self, var: str) -> torch.Tensor:
        # language=rst
        """
        Variable ``var`` of the target layer, likewise.
        """
        return self.topology.layout(getattr(self.target, var))

    def delivered_trace(self) -> torch.Tensor:
        # language=rst
        """
        The trace ``x`` of the source layer as it was when :meth:`compute` last delivered
        its spikes, in the form of :meth:`pre`. It holds the spikes that the target
        neurons have received by now, and no others. ``pre("x")`` is the trace after this
        step's spikes, which ``Network.run`` delivers one step later (with
        ``one_step=True`` at once, if the source layer was added before the target).

        Only for a connection with ``keep_delivered_trace = True``.
        """
        if self._delivered is None:
            raise RuntimeError(
                "no spikes were delivered yet: call the connection's compute() before "
                "update(), with keep_delivered_trace = True"
            )
        return self.topology.layout(self._delivered)

    ### The names of the older connection classes, over the first ``Weight`` feature ###

    def __setattr__(self, name, value) -> None:
        # ``Module`` would register an assigned Parameter past the property.
        if isinstance(getattr(type(self), name, None), property):
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    @property
    def _weight(self):
        from bindsnet.network.topology_features import Weight

        return next((f for f in self.pipeline if isinstance(f, Weight)), None)

    def _get_weight(self):
        weight = self._weight
        if weight is None:
            raise AttributeError("this connection has no Weight feature")
        return weight

    @property
    def w(self) -> torch.Tensor:
        # language=rst
        """
        The tensor of the ``Weight`` feature. For a sparse weight that the batch shares,
        the ``[source, target]`` matrix over the same stored numbers, to read only.
        Assigning copies into the feature. If a sparse matrix that is assigned stores
        other weights than before, the learning rule starts afresh, because it holds one
        number per stored weight.
        """
        value = self._get_weight().value
        if not value.is_sparse or len(value) > 1:
            return value
        matrix = _matrix(value)
        # A gradient would not pass through the class.
        return matrix if matrix.requires_grad else _ReadOnly.of(matrix, self, value)

    @w.setter
    def w(self, new: torch.Tensor) -> None:
        weight = self._get_weight()
        value, moved = weight.value, False
        if new is value:  # ``conn.w -= x`` has already written in place
            weight.apply_mask()
            return
        new = _read_tensor("w", new)
        if value.is_sparse:
            new = new if new.is_sparse else new.to_sparse()
            new = new.unsqueeze(0) if new.dim() < value.dim() else new
            new = new.coalesce().to(value.device)
            moved = not torch.equal(new._indices(), value._indices())
        if new.shape != value.shape:
            raise ValueError(
                f"w has shape {tuple(value.shape)}, not {tuple(new.shape)}"
            )
        with torch.no_grad():
            value.copy_(new)
        weight.apply_mask()
        self._fold_cache = None
        if moved:
            weight.learning_rule.reset_state_variables()

    @property
    def _target_bias(self):
        from bindsnet.network.topology_features import Bias

        shape = self.topology.bias_shape
        return next(
            (
                f
                for f in self.pipeline
                if isinstance(f, Bias) and f.value.shape == shape
            ),
            None,
        )

    @property
    def b(self) -> Optional[torch.Tensor]:
        # language=rst
        """
        The value of the ``Bias`` feature that has one number per target; None without.
        """
        self._get_weight()
        bias = self._target_bias
        return None if bias is None else bias.value

    @b.setter
    def b(self, new: torch.Tensor) -> None:
        b = self.b
        if new is b:  # ``conn.b += x`` has already written in place
            return
        if b is None:
            raise AttributeError(
                "this connection has no bias per target: build it with a Bias feature"
            )
        new = _read_tensor("b", new)
        if new.shape != b.shape:
            raise ValueError(f"b has shape {tuple(b.shape)}, not {tuple(new.shape)}")
        with torch.no_grad():
            b.copy_(new)
        self._fold_cache = None

    @property
    def wmin(self) -> Union[float, torch.Tensor]:
        # language=rst
        """
        Lower end of the weight's range, a number or a tensor as it was given.
        """
        return self._limit(0)

    @wmin.setter
    def wmin(self, low) -> None:
        self._set_limit(0, low)

    def _limit(self, i: int) -> Union[float, torch.Tensor]:
        r = self._get_weight().range[i]
        return (-np.inf, np.inf)[i] if r is None else r

    def _set_limit(self, i: int, new) -> None:
        weight, name = self._get_weight(), ("wmin", "wmax")[i]
        if new is not None:  # which stands for no limit
            given = _read_tensor(name, new, device=weight.value.device)
            if given.isnan().any():
                raise ValueError(f"{name} takes numbers, not NaN")
            _check_fit(name, given, weight.value.shape)
            if given.dim() or isinstance(new, (torch.Tensor, np.ndarray)):
                new = given
        weight.range = [new if j == i else r for j, r in enumerate(weight.range)]

    @property
    def wmax(self) -> Union[float, torch.Tensor]:
        # language=rst
        """
        Upper end of the weight's range, likewise.
        """
        return self._limit(1)

    @wmax.setter
    def wmax(self, high) -> None:
        self._set_limit(1, high)

    @property
    def norm(self) -> Optional[Union[float, torch.Tensor]]:
        # language=rst
        """
        What ``normalize`` makes the absolute weights of a target sum to.
        """
        return self._get_weight().norm

    @norm.setter
    def norm(self, norm) -> None:
        weight = self._get_weight()
        weight.norm = weight._read_norm(norm, weight.value.device)

    @property
    def update_rule(self):
        # language=rst
        """
        The learning rule of the ``Weight`` feature.
        """
        return self._get_weight().learning_rule

    @update_rule.setter
    def update_rule(self, rule) -> None:
        raise AttributeError(
            "a connection gets its learning rule when it is built: Weight(..., "
            "learning_rule=...), or update_rule=... in an MCC_ function"
        )

    @property
    def sparse_compute(self) -> bool:
        # language=rst
        """
        Whether only the weights of source neurons that spiked are read, see ``Dense``.
        """
        return getattr(self.topology, "sparse_compute", False)

    @sparse_compute.setter
    def sparse_compute(self, on: bool) -> None:
        if not isinstance(self.topology, Dense):
            raise ValueError("sparse_compute works only on the Dense shape")
        self.topology.sparse_compute = on

    ### Saving and loading ###

    # Pipeline features are not submodules, so their values are saved and loaded here,
    # under "<prefix>feature.<feature name>". Behind a dot follow the feature's other
    # state, its sign per source neuron ("positive") and, if it learns, its limits ("low",
    # "high") and the state of its learning rule ("rule.<x>"). The shape's own state is
    # under "<prefix>topology.<x>".

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        names = [f.name for f in self.pipeline]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(
                f"pipeline feature names must be unique to save the state: {repeated}"
            )
        saved = {}
        for f in self.pipeline:
            value = getattr(f, "value", None)  # sub-features have no value
            if not isinstance(value, torch.Tensor):
                continue
            key = f"feature.{f.name}"
            saved[key] = value
            extra = getattr(f, "extra_state_tensors", dict)()
            saved.update({f"{key}.{k}": v for k, v in extra.items()})
            if getattr(f, "positive", None) is not None:
                saved[f"{key}.positive"] = f.positive
            if hasattr(f, "load_mask") and f.mask is not None:
                saved[f"{key}.mask"] = f.mask
            if getattr(f, "_learns", False):
                saved.update({f"{key}.{k}": v for k, v in f._limits_to_save().items()})
            rule = getattr(f, "learning_rule", None)
            if hasattr(rule, "state_tensors"):
                state = rule.state_tensors()
                saved.update({f"{key}.rule.{k}": v for k, v in state.items()})
        for name in self.topology.state:
            saved[f"topology.{name}"] = getattr(self.topology, name)
        for key, value in saved.items():
            destination[prefix + key] = value if keep_vars else value.detach()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self._rename_old_keys(state_dict, prefix, error_msgs)
        _load_window(self, state_dict, prefix, "out_w")
        _load_window(self, state_dict, prefix, "s_w")
        loaded = set()

        def take(key, missing=True):
            if key in state_dict:
                loaded.add(key)
                return state_dict[key]
            if strict and missing:
                missing_keys.append(key)
            return None

        for f in self.pipeline:
            value = getattr(f, "value", None)
            if not isinstance(value, torch.Tensor):
                continue
            key = f"{prefix}feature.{f.name}"
            saved = take(key)
            if saved is not None:
                self._load_value(f, saved, key, error_msgs)
            extras, now = {}, getattr(f, "extra_state_tensors", dict)()
            optional = getattr(f, "_optional", ())  # the feature checks their shape
            for name in dict.fromkeys((*now, *optional)):
                t = take(f"{key}.{name}", missing=name not in optional)
                first = name in getattr(f, "_per_sample", ())  # any number of samples
                if t is None or name in optional:
                    pass
                elif t.shape[first:] != now[name].shape[first:]:
                    error_msgs.append(
                        f"size mismatch for {key}.{name}: the checkpoint has shape "
                        f"{tuple(t.shape)}, the current one {tuple(now[name].shape)}."
                    )
                    continue
                if t is not None:
                    extras[name] = t
            if extras:
                try:
                    f.load_extra_state_tensors(extras)
                except ValueError as error:
                    error_msgs.append(f"{key}: {error}")
            if hasattr(f, "load_mask"):  # a ``Weight``
                mask = take(f"{key}.mask", missing=f.mask is not None)
                try:
                    f.load_mask(mask)
                except ValueError as error:
                    error_msgs.append(f"{key}.mask: {error}")
            if saved is None:
                continue
            # The signs and the rule state of a file belong to its own options. A
            # network with another rule, or none, takes only the weights.
            positive = take(f"{key}.positive", missing=False)
            if getattr(f, "positive", None) is not None:
                # Files from before 0.4.0 have no signs: they follow from the weights.
                if positive is None:
                    positive = getattr(f, "enforce_polarity", True)
                f.fix_signs(self.topology, positive)
            elif positive is not None:
                warnings.warn(
                    f"feature {f.name!r}: the file holds the signs of its source neurons "
                    "(enforce_polarity), and this connection was built without: its "
                    "weights may change sign"
                )
            limits = [take(f"{key}.{end}", missing=False) for end in ("low", "high")]
            if None not in limits and getattr(f, "_learns", False):
                f._load_limits(limits)
            start = f"{key}.rule."
            state = {k[len(start) :]: k for k in state_dict if k.startswith(start)}
            state = {name: take(k) for name, k in state.items()}
            rule = getattr(f, "learning_rule", None)
            if hasattr(rule, "state_tensors"):
                # What a rule had not saved starts afresh.
                same = set(state) <= rule._state_names
                rule.load_state_tensors(state if same else {})
        for name in self.topology.state:
            key = f"{prefix}topology.{name}"
            t, now = take(key), getattr(self.topology, name)
            if t is not None and t.shape[1:] != now.shape[1:]:
                error_msgs.append(
                    f"size mismatch for {key}: the checkpoint has shape "
                    f"{tuple(t.shape)}, the current one {tuple(now.shape)}."
                )
            elif t is not None:  # on the device and in the type of the present one
                setattr(self.topology, name, t.detach().clone().to(now))
        self._fold_cache = None
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        unexpected_keys[:] = [k for k in unexpected_keys if k not in loaded]

    @staticmethod
    def _load_value(feature, saved, key, error_msgs) -> None:
        value = feature.value
        if value.is_sparse and not saved.is_sparse and saved.shape == value.shape[1:]:
            # Up to 0.3.5 ``sparse=True`` without a value was ignored. Such a feature
            # stores every weight.
            if value._nnz() == value.numel():
                saved = torch.sparse_coo_tensor(
                    value._indices(),
                    saved.flatten().to(value.device),
                    value.shape,
                    check_invariants=False,
                    is_coalesced=True,
                )
        if (
            saved.is_sparse
            and value.is_sparse
            and saved.dim() == value.dim() == 3
            and saved.shape[1:] == value.shape[1:]
            and saved.size(0) != value.size(0)
        ):
            # Another number of copies: up to 0.3.5 a sparse value was saved once per
            # sample. Copies that are equal, up to the rounding of their normalization,
            # become the shared one. Others are kept.
            saved = _without_zeros(saved)
            first = torch.stack([saved[0]] * len(saved))
            # Both with a number wherever one of them stores one.
            copies, firsts = (
                (x + 0 * y).coalesce() for x, y in ((saved, first), (first, saved))
            )
            if torch.allclose(copies.values(), firsts.values()):
                saved = saved[0].unsqueeze(0)
            _write_data(value, _without_zeros(saved.to(value.device, value.dtype)))
        elif saved.shape != value.shape or saved.is_sparse != value.is_sparse:
            error_msgs.append(
                f"size mismatch for {key}: copying a "
                f"{'sparse' if saved.is_sparse else 'dense'} tensor of shape "
                f"{tuple(saved.shape)} from checkpoint, the current one is "
                f"{'sparse' if value.is_sparse else 'dense'} with shape "
                f"{tuple(value.shape)}."
            )
        else:
            with torch.no_grad():
                value.copy_(saved)

    def _rename_old_keys(self, state_dict, prefix, error_msgs) -> None:
        # language=rst
        """
        Give the entries of a ``state_dict`` that was saved from one of the older
        connection classes their present names.
        """
        for name in self.topology.state:
            if prefix + name in state_dict:
                old = state_dict.pop(prefix + name)
                if old.shape == (0,):  # saved before the first step: nothing counted
                    old = torch.zeros_like(getattr(self.topology, name))
                state_dict[f"{prefix}topology.{name}"] = old
        if self.topology.param_shape is None:
            # The older classes saved limits also where there is no weight.
            for name in ("wmin", "wmax"):
                state_dict.pop(prefix + name, None)
        weight = self._weight
        if weight is None or prefix + "w" not in state_dict:
            return
        key = f"{prefix}feature.{weight.name}"
        w = state_dict.pop(prefix + "w")
        # A sparse feature has its number of copies in front.
        state_dict[key] = w.unsqueeze(0).coalesce() if w.is_sparse else w
        bounds = list(weight.range)
        for i, name in enumerate(("wmin", "wmax")):
            if prefix + name in state_dict:
                r = state_dict.pop(prefix + name)
                bounds[i] = r.item() if r.numel() == 1 else r.to(weight.value.device)
        weight.range = bounds
        if prefix + "Dales_rule" in state_dict:
            state_dict[f"{key}.positive"] = state_dict.pop(prefix + "Dales_rule")
        if prefix + "mask" in state_dict:  # of ``LocalConnection``
            state_dict[f"{key}.mask"] = state_dict.pop(prefix + "mask")
            state_dict.pop(prefix + "locations", None)  # the mask holds the same places
        b = state_dict.pop(prefix + "b", None)
        if b is not None:
            bias = self._target_bias
            if bias is not None:
                state_dict[f"{prefix}feature.{bias.name}"] = b
            elif b.any():
                error_msgs.append(
                    f"{prefix}b: the checkpoint has a bias per target neuron, this "
                    "connection has none; build it with b=... or a Bias feature"
                )

    def __setstate__(self, state) -> None:
        super().__setstate__(state)
        self.__dict__["_fold_cache"] = None
        for f in self.pipeline:
            value = getattr(f, "value", None)
            if isinstance(value, torch.Tensor):  # ``map_location`` moves only tensors
                self.device = value.device
            if getattr(f, "connection", f) is None:
                f.connection = self
        if "topology" in self.__dict__:
            return
        # Pickled by 0.3.5: no shape, no window of spikes, and features that knew neither
        # their connection nor, once built, their range.
        shape = Dense(self.__dict__.pop("sparse_compute", False))
        shape.bind(self.source, self.target)
        shape.connected = True
        self.topology = shape
        self.register_buffer("s_w", None)
        for f in self.pipeline:
            rule = getattr(f, "learning_rule", None)
            if rule is None:  # a sub-feature
                continue
            f._shape = shape
            if "range" not in f.__dict__:
                held = getattr(rule, "feature", None)
                # A ``NoOp`` held no limits, and is tied to ``f`` again by now.
                none = held is None or held is f
                f.range = [-np.inf, np.inf] if none else list(held.range)
            rule.feature = None if f.parent_feature is not None else f
            if rule.feature is not None:
                rule._adopt_old_state()
            if getattr(rule, "enforce_polarity", False):
                f.fix_signs(shape)

    ### A step ###

    def _apply(self, fn, recurse=True):
        self._fold_cache = None
        return super()._apply(fn, recurse)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Direct incoming spikes through the connection's feature pipeline.

        Each feature's ``compute`` returns a value in the form of the weights
        (``topology.param_shape``); how it folds is set by the feature's ``op``
        (``"mul"`` default, ``"add"``, ``"sub"``). Folding the recurrence (start
        ``A = 1``, ``B = 0``):

        * ``mul`` factor ``a``: ``A <- a * A`` and ``B <- a * B``
        * ``add`` term  ``b``: ``B <- B + b``
        * ``sub`` term  ``b``: ``B <- B - b``

        A feature with ``op = "spikes"`` changes ``s`` before it meets ``A``. A ``Delay``
        acts before all others, which get the spikes that arrive. With one delay per
        synapse there is no one row of arrivals, and they get the spikes that were fired.

        ``B`` stays ``None`` (unallocated) unless an additive feature is present, so a
        purely multiplicative pipeline is exactly the shape's product of ``s`` and ``A``.

        :param s: Incoming spikes, shape ``[batch, *source.shape]``.
        :return: Post-synaptic input, shape ``[batch, *target.shape]``.
        """
        if self.keep_delivered_trace:
            # A copy: the layer changes its trace in place. On a GPU a product costs a run
            # less time than ``clone``, which is a memory copy. Past ``Module.__setattr__``.
            x = self.source.x
            self.__dict__["_delivered"] = x * 1.0 if x.is_cuda else x.clone()
        s, fold = self._arrive(s)
        out = self._output(s, fold)
        for fn in fold.deferred:
            fn()
        if self.traces:
            self.activity = out.flatten(1)
        return out

    def _arrive(self, s: torch.Tensor) -> tuple:
        # The spikes as they reach the weights, and the features combined.
        fold = self._fold_cache
        stale = fold is None or not fold.fresh(self.pipeline)
        if stale and (self._searched != self.pipeline or self._has_each_synapse()):
            self._find_delay()
        delay = self._delay
        if delay is not None:
            if self.keep_delivered_trace and self._delivered is not None:
                x = delay.late("sent_trace", self._delivered)
                self.__dict__["_delivered"] = x
            elif self.source.traces and delay.is_read_early():
                delay.late("sent_trace", self.source.x)
            late = delay.compute(s)
            if not delay.per_synapse:
                s = late
        if stale:
            fold = self._fold(s.flatten(1))
        for f in fold.on_spikes:
            s = f.compute(s)
        if delay is not None and delay.per_synapse:
            # There is no one row of arrivals. What changes the size of a spike depends on
            # the time between spikes only, so it may as well act before the delay.
            s = delay._late_resized(s if fold.on_spikes else None, late)
        return s, fold

    def _output(self, s: torch.Tensor, fold: _Fold) -> torch.Tensor:
        # ``[batch, *target.shape]``
        if fold.averaged:
            out = mean_per_sample(s, len(self.target.shape)) * fold.a
        else:
            out = self.topology.apply(s, fold.a, fold.bias)
        out = out if fold.offset is None else out + fold.offset
        if out.size(0) != s.size(0):
            raise ValueError(
                f"a feature has values for {len(out)} samples, the batch has {len(s)}"
            )
        return out

    def _fold(self, s: torch.Tensor) -> _Fold:
        # language=rst
        """
        Combine the features into one set of effective weights, and keep it for the
        next steps if every feature is constant.

        :param s: Incoming spikes, ``[batch, source.n]``.
        """
        topology, shape = self.topology, self.topology.param_shape
        a = b = bias = None  # A and B of compute(), and an offset given per target
        deferred, on_spikes, made_from, constant = (), (), [], True
        averaged = may_learn = large = False
        for f in self.pipeline:
            op = getattr(f, "op", "mul")
            if op == "spikes":  # has no part in ``a``, so it does not make it stale
                if f is not self._delay:  # which has acted already
                    on_spikes += (f,)
                continue
            factor = f.compute(s)
            # Side effects of a step (weight normalization at every time step) run
            # after the output is computed.
            d = getattr(f, "defer", None)
            if d is not None:
                deferred += (d,)
            # What a method that was replaced on the object does is not known.
            own = vars(f).keys() & {"compute", "update"}
            if getattr(f, "is_static", True) and not own:
                value = getattr(f, "value", None)
                count = change_count(value) if isinstance(value, torch.Tensor) else None
                if value is not None:
                    made_from.append((f, value, count))
                may_learn = may_learn or count is None
                may_learn = may_learn or getattr(f, "_may_learn", lambda: True)()
            else:
                constant = False
            averaged = averaged or op == "mean"
            if factor is None:  # sub-features only have side effects
                continue
            if isinstance(factor, torch.Tensor) and factor.is_sparse:
                # ``[copies, source, target]``: one copy, shared by the batch, becomes
                # a matrix; one per sample is applied per sample.
                one = factor.size(0) == 1
                if factor.dim() > 1 and topology._large:
                    if factor.requires_grad and torch.is_grad_enabled():
                        raise ValueError(
                            f"feature {f.name!r}: torch computes the gradient of a "
                            "sparse matrix as a full one, which is too large between "
                            "this many neurons"
                        )
                    large, factor = True, factor.coalesce()
                    factor = _matrix(factor) if one and factor.dim() == 3 else factor
                else:
                    factor = factor.to_dense()
                    factor = factor.view(shape) if one else factor
            if large and op == "mul":
                a = factor if a is None else _fold_sparse(op, a, factor, f.name)
                b = b if b is None else _fold_sparse(op, b, factor, f.name)
            elif op == "mul":
                a = factor if a is None else a * factor
                if b is not None:
                    b = b * factor
            else:
                term = factor if op == "add" else -factor
                if getattr(f, "per_target", False):
                    bias = term if bias is None else bias + term
                elif large and b is not None:
                    b = _fold_sparse(op, b, term, f.name)
                else:
                    b = term if b is None else b + term
        if shape is not None:  # else there are no weights
            # A feature may give a number; without any factor every weight is 1.
            a = 1.0 if a is None else a
            if not isinstance(a, torch.Tensor):
                a = torch.tensor(float(a)).to(s.device)
            if large and a.shape[-2:] != shape:
                raise ValueError(
                    "no feature of this connection says which synapses it has, and "
                    "between this many neurons it cannot have all: give it a sparse "
                    "Weight"
                )
            a = spread(a, shape)
            if not a.is_floating_point():
                a = a.float()
        if b is not None and not isinstance(b, torch.Tensor):
            b = torch.tensor(float(b)).to(s.device)
        offset = None if b is None else topology.offset(b)
        if averaged:
            if bias is not None:
                silence = torch.zeros(1, *self.source.shape, device=a.device)
                nothing = torch.zeros(
                    shape, device=a.device, dtype=a.dtype, layout=a.layout
                )
                shown = topology.apply(silence, nothing, bias)
                offset, bias = shown if offset is None else offset + shown, None
            a = topology.offset(a)
        if len(made_from) == 1 and a is made_from[0][1]:
            # One weight and nothing else: ``a`` is its own tensor, which shows a change
            # in place by itself.
            made_from = [(*made_from[0][:2], None)]
            if len(self.pipeline) == 1 + len(on_spikes) + (self._delay is not None):
                may_learn = not made_from[0][0].value_only
        elif any(n is None and isinstance(v, torch.Tensor) for _, v, n in made_from):
            # Made in inference mode: torch does not count its changes, so nothing would
            # show that the result is out of date.
            constant = False
        masked = [
            f for f in self.pipeline if hasattr(f, "_mask_holds") and f.mask is not None
        ]
        if any(f._gets_gradient() for f in masked):
            constant = False  # each step a graph of its own, which passes back once
        # A gradient passes back through a graph once, so a new one after each step.
        for x in (a, bias, offset):
            may_learn = may_learn or (x is not None and x.grad_fn is not None)
        fold = _Fold()
        fold.pipeline = self.pipeline[:]  # a list or a tuple, as it was given
        fold.a, fold.bias, fold.offset, fold.averaged = a, bias, offset, averaged
        fold.deferred, fold.made_from, fold.may_learn = deferred, made_from, may_learn
        fold.on_spikes, fold.masked = on_spikes, masked
        self.__dict__["_fold_cache"] = fold if constant else None
        return fold

    def compute_window(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Post-synaptic input for CSRM targets: the last ``target.res_window_size``
        outputs of :meth:`compute`, newest last, shape
        ``[batch, window, *target.shape]``. The pipeline runs once per step, on that
        step's spikes, so features with state advance once per step. Each past
        output keeps the weights of its own step. A connection made by an ``MCC_``
        function applies the current weights to past spikes instead, as
        ``Connection.compute_window`` does; with static weights the two agree.

        :param s: Incoming spikes, shape ``[batch, *source.shape]``.
        """
        name = "s_w" if self._old_habits else "out_w"
        if self._old_habits:
            new, fold = self._arrive(s)
        else:
            new = self.compute(s)
        past = getattr(self, name)
        if past is None or past.size(0) != s.size(0):
            past = torch.zeros(
                s.size(0),
                self.target.res_window_size,
                *new.shape[1:],
                device=new.device,
                dtype=new.dtype,
            )
        past = torch.cat((past[:, 1:], new[:, None]), 1)
        setattr(self, name, past)
        if not self._old_habits:
            return past

        if fold.offset is None and fold.a.dim() == len(self.topology.param_shape):
            out = self._output(past.flatten(0, 1), fold).unflatten(0, past.shape[:2])
        else:  # weights or offsets that may differ per sample
            out = torch.stack([self._output(p, fold) for p in past.unbind(1)], 1)
        for fn in fold.deferred:
            fn()
        if self.traces:
            self.activity = out[:, -1].flatten(1)
        return out

    def update(self, mask: Optional[torch.Tensor] = None, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.

        :param mask: Bool tensor in the form of the weights: where it is :code:`True`,
            the weight becomes 0, also without learning.

        Keyword arguments:

        :param bool learning: Whether to allow connection updates.
        """
        if self._delay is not None:
            self._delay.remember(self.source)
        if kwargs.get("learning", self._old_habits) and not self.manual_update:
            # Pipeline learning. A feature driven by an ``Updating`` sub-feature
            # learns when that entry runs, so it is not updated a second time here.
            driven = [
                f.parent for f in self.pipeline if getattr(f, "drives_update", False)
            ]
            delay = self._delay
            for f in self.pipeline:
                if f is not delay and not any(f is d for d in driven):
                    f.update(**kwargs)
            if delay is not None and not any(delay is d for d in driven):
                delay.update(**kwargs)  # last: the other rules read by these delays
            if self._fold_cache is not None and self._fold_cache.may_learn:
                # ``Module.__setattr__`` takes ten times as long, at every step.
                self.__dict__["_fold_cache"] = None
        if mask is not None:
            weight = self._weight
            if weight is None:
                raise ValueError("a mask needs a connection with a Weight feature")
            weight.mask_(mask)
            # A tensor made in inference mode does not count its changes.
            self.__dict__["_fold_cache"] = None

    def normalize(self) -> None:
        # language=rst
        """
        Normalize all features in the connection.
        """
        # Normalize pipeline features
        self._fold_cache = None
        for f in self.pipeline:
            # A limit or a weight may be changed through ``.data``, which is not counted.
            vars(f).pop("_bounds", None)
            vars(f).pop("_held", None)
            vars(f).pop("_bounded", None)
            f.normalize()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self._fold_cache = None
        self.out_w = self.s_w = None
        for f in self.pipeline:
            f.reset_state_variables()
        for name in self.topology.state:
            fresh = torch.zeros_like(getattr(self.topology, name))
            setattr(self.topology, name, fresh)


class Conv1dConnection(AbstractConnection):
    # language=rst
    """
    Specifies one-dimensional convolutional synapses between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_Conv1dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``Conv1dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: the size of 1-D convolutional kernel.
        :param stride: stride for convolution.
        :param padding: padding for convolution.
        :param dilation: dilation for convolution.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """
        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        if dilation != 1:
            raise NotImplementedError(
                "Dilation is not currently supported for 1-D spiking convolution."
            )

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.in_channels, input_size = (source.shape[0], source.shape[1])
        self.out_channels, output_size = (target.shape[0], target.shape[1])

        conv_size = (input_size - self.kernel_size + 2 * self.padding) / self.stride + 1
        shape = (self.in_channels, self.out_channels, int(conv_size))

        error = (
            "Target dimensionality must be (out_channels, ?,"
            "(input_size - filter_size + 2 * padding) / stride + 1,"
        )

        assert target.shape[0] == shape[1] and target.shape[1] == shape[2], error

        w = kwargs.get("w", None)
        inf = torch.tensor(np.inf)
        if w is None:
            if (self.wmin == -inf).any() or (self.wmax == inf).any():
                w = torch.clamp(
                    torch.rand(self.out_channels, self.in_channels, self.kernel_size),
                    self.wmin,
                    self.wmax,
                )
            else:
                w = (self.wmax - self.wmin) * torch.rand(
                    self.out_channels, self.in_channels, self.kernel_size
                )
                w += self.wmin
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -inf).any() or (self.wmax != inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(
            kwargs.get("b", torch.zeros(self.out_channels)), requires_grad=False
        )

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute convolutional pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        return F.conv1d(
            s.float(),
            self.w,
            self.b,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize weights along the first axis according to total weight per target
        neuron. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in place
            w = self.w.view(self.w.shape[0] * self.w.shape[1], self.w.shape[2])

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()


class Conv2dConnection(AbstractConnection):
    # language=rst
    """
    Specifies two-dimensional convolutional synapses between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_Conv2dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``Conv2dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Horizontal and vertical size of convolutional kernels.
        :param stride: Horizontal and vertical stride for convolution.
        :param padding: Horizontal and vertical padding for convolution.
        :param dilation: Horizontal and vertical dilation for convolution.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """
        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)

        self.in_channels, input_height, input_width = (
            source.shape[0],
            source.shape[1],
            source.shape[2],
        )
        self.out_channels, output_height, output_width = (
            target.shape[0],
            target.shape[1],
            target.shape[2],
        )

        width = (
            input_height - self.kernel_size[0] + 2 * self.padding[0]
        ) / self.stride[0] + 1
        height = (
            input_width - self.kernel_size[1] + 2 * self.padding[1]
        ) / self.stride[1] + 1
        shape = (self.in_channels, self.out_channels, int(width), int(height))

        error = (
            "Target dimensionality must be (out_channels, ?,"
            "(input_height - filter_height + 2 * padding_height) / stride_height + 1,"
            "(input_width - filter_width + 2 * padding_width) / stride_width + 1"
        )

        assert (
            target.shape[0] == shape[1]
            and target.shape[1] == shape[2]
            and target.shape[2] == shape[3]
        ), error

        w = kwargs.get("w", None)
        inf = torch.tensor(np.inf)
        if w is None:
            if (self.wmin == -inf).any() or (self.wmax == inf).any():
                w = torch.clamp(
                    torch.rand(self.out_channels, self.in_channels, *self.kernel_size),
                    self.wmin,
                    self.wmax,
                )
            else:
                w = (self.wmax - self.wmin) * torch.rand(
                    self.out_channels, self.in_channels, *self.kernel_size
                )
                w += self.wmin
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -inf).any() or (self.wmax != inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(
            kwargs.get("b", torch.zeros(self.out_channels)), requires_grad=False
        )

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute convolutional pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        return F.conv2d(
            s.float(),
            self.w,
            self.b,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize weights along the first axis according to total weight per target
        neuron. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in place
            w = self.w.view(
                self.w.shape[0] * self.w.shape[1], self.w.shape[2] * self.w.shape[3]
            )

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()


class Conv3dConnection(AbstractConnection):
    # language=rst
    """
    Specifies three-dimensional convolutional synapses between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_Conv3dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int, int]],
        stride: Union[int, Tuple[int, int, int]] = 1,
        padding: Union[int, Tuple[int, int, int]] = 0,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``Conv3dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Depth-wise, horizontal, and vertical  size of convolutional kernels.
        :param stride: Depth-wise, horizontal, and vertical stride for convolution.
        :param padding: Depth-wise, horizontal, and vertical  padding for convolution.
        :param dilation: Depth-wise, horizontal and vertical dilation for convolution.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """
        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        if dilation != 1 and dilation != (1, 1, 1):
            raise NotImplementedError(
                "Dilation is not currently supported for 3-D spiking convolution."
            )

        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)

        self.in_channels, input_depth, input_height, input_width = (
            source.shape[0],
            source.shape[1],
            source.shape[2],
            source.shape[3],
        )
        self.out_channels, output_depth, output_height, output_width = (
            target.shape[0],
            target.shape[1],
            target.shape[2],
            target.shape[3],
        )

        depth = (input_depth - self.kernel_size[0] + 2 * self.padding[0]) / self.stride[
            0
        ] + 1
        width = (
            input_height - self.kernel_size[1] + 2 * self.padding[1]
        ) / self.stride[1] + 1
        height = (
            input_width - self.kernel_size[2] + 2 * self.padding[2]
        ) / self.stride[2] + 1

        shape = (
            self.in_channels,
            self.out_channels,
            int(depth),
            int(width),
            int(height),
        )

        error = (
            "Target dimensionality must be (out_channels, ?,"
            "(input_depth - filter_depth + 2 * padding_depth) / stride_depth + 1,"
            "(input_height - filter_height + 2 * padding_height) / stride_height + 1,"
            "(input_width - filter_width + 2 * padding_width) / stride_width + 1"
        )

        assert (
            target.shape[0] == shape[1]
            and target.shape[1] == shape[2]
            and target.shape[2] == shape[3]
            and target.shape[3] == shape[4]
        ), error

        w = kwargs.get("w", None)
        inf = torch.tensor(np.inf)
        if w is None:
            if (self.wmin == -inf).any() or (self.wmax == inf).any():
                w = torch.clamp(
                    torch.rand(self.out_channels, self.in_channels, *self.kernel_size),
                    self.wmin,
                    self.wmax,
                )
            else:
                w = (self.wmax - self.wmin) * torch.rand(
                    self.out_channels, self.in_channels, *self.kernel_size
                )
                w += self.wmin
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -inf).any() or (self.wmax != inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(
            kwargs.get("b", torch.zeros(self.out_channels)), requires_grad=False
        )

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute convolutional pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        return F.conv3d(
            s.float(),
            self.w,
            self.b,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize weights along the first axis according to total weight per target
        neuron. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in place
            w = self.w.view(
                self.w.shape[0] * self.w.shape[1],
                self.w.shape[2] * self.w.shape[3] * self.w.shape[4],
            )

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()


class MaxPool1dConnection(AbstractConnection):
    # language=rst
    """
    Specifies max-pooling synapses between one or two populations of neurons by keeping
    online estimates of maximally firing neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_MaxPool1dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``MaxPool1dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: the size of 1-D convolutional kernel.
        :param stride: stride for convolution.
        :param padding: padding for convolution.
        :param dilation: dilation for convolution.

        Keyword arguments:

        :param decay: Decay rate of online estimates of average firing activity.
        """
        super().__init__(source, target, None, None, 0.0, **kwargs)

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.register_buffer("firing_rates", torch.zeros(source.s.shape))

        from ..learning import NoOp

        # Initialize learning rule
        if self.update_rule is not None and (self.update_rule == NoOp):
            self.update_rule = self.update_rule()

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute max-pool pre-activations given spikes using online firing rate
        estimates.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        if self.firing_rates.shape != s.shape:  # batch size changed
            self.firing_rates = torch.zeros_like(s, dtype=torch.float)
        if self.decay is not None:  # no decay given: plain spike counts
            self.firing_rates -= self.decay * self.firing_rates
        self.firing_rates += s.float()

        _, indices = F.max_pool1d(
            self.firing_rates,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=True,
        )

        return s.flatten(2).gather(2, indices.flatten(2)).view_as(indices).float()

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        No weights -> no normalization.
        """

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.firing_rates = torch.zeros(
            self.source.batch_size,
            *(self.source.s.shape[1:]),
            device=self.firing_rates.device,
        )


class MaxPool2dConnection(AbstractConnection):
    # language=rst
    """
    Specifies max-pooling synapses between one or two populations of neurons by keeping
    online estimates of maximally firing neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_MaxPool2dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``MaxPool2dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Horizontal and vertical size of convolutional kernels.
        :param stride: Horizontal and vertical stride for convolution.
        :param padding: Horizontal and vertical padding for convolution.
        :param dilation: Horizontal and vertical dilation for convolution.

        Keyword arguments:

        :param decay: Decay rate of online estimates of average firing activity.
        """
        super().__init__(source, target, None, None, 0.0, **kwargs)

        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)

        self.register_buffer("firing_rates", torch.zeros(source.s.shape))

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute max-pool pre-activations given spikes using online firing rate
        estimates.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        if self.firing_rates.shape != s.shape:  # batch size changed
            self.firing_rates = torch.zeros_like(s, dtype=torch.float)
        if self.decay is not None:  # no decay given: plain spike counts
            self.firing_rates -= self.decay * self.firing_rates
        self.firing_rates += s.float()

        _, indices = F.max_pool2d(
            self.firing_rates,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=True,
        )

        return s.flatten(2).gather(2, indices.flatten(2)).view_as(indices).float()

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        No weights -> no normalization.
        """

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.firing_rates = torch.zeros(
            self.source.batch_size,
            *(self.source.s.shape[1:]),
            device=self.firing_rates.device,
        )


class MaxPoo3dConnection(AbstractConnection):
    # language=rst
    """
    Specifies max-pooling synapses between one or two populations of neurons by keeping
    online estimates of maximally firing neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_MaxPool3dConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int, int]],
        stride: Union[int, Tuple[int, int, int]] = 1,
        padding: Union[int, Tuple[int, int, int]] = 0,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``MaxPool3dConnection`` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Depth-wise, horizontal and vertical size of convolutional kernels.
        :param stride: Depth-wise, horizontal and vertical stride for convolution.
        :param padding: Depth-wise, horizontal and vertical padding for convolution.
        :param dilation: Depth-wise, horizontal and vertical dilation for convolution.

        Keyword arguments:

        :param decay: Decay rate of online estimates of average firing activity.
        """
        super().__init__(source, target, None, None, 0.0, **kwargs)

        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)

        self.register_buffer("firing_rates", torch.zeros(source.s.shape))

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute max-pool pre-activations given spikes using online firing rate
        estimates.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        if self.firing_rates.shape != s.shape:  # batch size changed
            self.firing_rates = torch.zeros_like(s, dtype=torch.float)
        if self.decay is not None:  # no decay given: plain spike counts
            self.firing_rates -= self.decay * self.firing_rates
        self.firing_rates += s.float()

        _, indices = F.max_pool3d(
            self.firing_rates,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            return_indices=True,
        )

        return s.flatten(2).gather(2, indices.flatten(2)).view_as(indices).float()

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        No weights -> no normalization.
        """

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.firing_rates = torch.zeros(
            self.source.batch_size,
            *(self.source.s.shape[1:]),
            device=self.firing_rates.device,
        )


class LocalConnection(AbstractConnection):
    # language=rst
    """
    Specifies a locally connected connection between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_LocalConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]],
        n_filters: int,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a ``LocalConnection2D`` object. Source population should have
        square size

        Neurons in the post-synaptic population are ordered by receptive field; that is,
        if there are ``n_conv`` neurons in each post-synaptic patch, then the first
        ``n_conv`` neurons in the post-synaptic population correspond to the first
        receptive field, the second ``n_conv`` to the second receptive field, and so on.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Horizontal and vertical size of convolutional kernels.
        :param stride: Horizontal and vertical stride for convolution.
        :param n_filters: Number of locally connected filters per pre-synaptic region.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        :param Tuple[int, int] input_shape: Shape of input population if it's not
            ``[sqrt, sqrt]``.
        """

        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        kernel_size = _pair(kernel_size)
        stride = _pair(stride)

        self.kernel_size = kernel_size
        self.stride = stride
        self.n_filters = n_filters

        shape = kwargs.get("input_shape", None)
        if shape is None:
            sqrt = int(np.sqrt(source.n))
            shape = _pair(sqrt)

        if kernel_size == shape:
            conv_size = [1, 1]
        else:
            conv_size = (
                int((shape[0] - kernel_size[0]) / stride[0]) + 1,
                int((shape[1] - kernel_size[1]) / stride[1]) + 1,
            )

        self.conv_size = conv_size

        conv_prod = int(np.prod(conv_size))
        kernel_prod = int(np.prod(kernel_size))

        assert target.n == n_filters * conv_prod, (
            f"Total neurons in target layer must be {n_filters * conv_prod}. "
            f"Got {target.n}."
        )

        locations = torch.zeros(
            kernel_size[0], kernel_size[1], conv_size[0], conv_size[1]
        ).long()
        for c1 in range(conv_size[0]):
            for c2 in range(conv_size[1]):
                for k1 in range(kernel_size[0]):
                    for k2 in range(kernel_size[1]):
                        location = (
                            c1 * stride[0] * shape[1]
                            + c2 * stride[1]
                            + k1 * shape[0]
                            + k2
                        )
                        locations[k1, k2, c1, c2] = location

        self.register_buffer("locations", locations.view(kernel_prod, conv_prod))
        w = kwargs.get("w", None)

        if w is None:
            # Calculate unbounded weights
            w = torch.zeros(source.n, target.n)
            for f in range(n_filters):
                for c in range(conv_prod):
                    for k in range(kernel_prod):
                        w[self.locations[k, c], f * conv_prod + c] = np.random.rand()

            # Bind weights to given range
            if (self.wmin == -np.inf).any() or (self.wmax == np.inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            else:
                w = self.wmin + w * (self.wmax - self.wmin)
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)

        self.w = Parameter(w, requires_grad=False)

        self.register_buffer("mask", self.w == 0)

        self.b = Parameter(kwargs.get("b", torch.zeros(target.n)), requires_grad=False)

        if self.norm is not None:
            self.norm *= kernel_prod

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        # Compute multiplication of pre-activations by connection weights.
        a_post = (
            s.float().view(s.size(0), -1) @ self.w.view(self.source.n, self.target.n)
            + self.b
        )
        return a_post.view(s.size(0), *self.target.shape)

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.

        Keyword arguments:

        :param BoolTensor mask: Boolean mask determining which weights to clamp to zero.
        """
        if kwargs["mask"] is None:
            kwargs["mask"] = self.mask

        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize weights so each target neuron has sum of connection weights equal to
        ``self.norm``.
        """
        if self.norm is not None:
            w = self.w.view(self.source.n, self.target.n)
            w_sum = w.sum(0, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()


class LocalConnection1D(AbstractConnection):
    """
    Specifies a one-dimensional local connection between one or two population of neurons supporting multi-channel inputs with shape (C, H);
    The logic is different from the original LocalConnection implementation (where masks were used with normal dense connections).

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_LocalConnection1D`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: int,
        stride: int,
        n_filters: int,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        """
        Instantiates a 'LocalConnection1D` object. Source population can be multi-channel.
        Neurons in the post-synaptic population are ordered by receptive field, i.e.,
        if there are `n_conv` neurons in each post-synaptic patch, then the first
        `n_conv` neurons in the post-synaptic population correspond to the first
        receptive field, the second ``n_conv`` to the second receptive field, and so on.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: size of convolutional kernels.
        :param stride: stride for convolution.
        :param n_filters: Number of locally connected filters per pre-synaptic region.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """

        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        self.kernel_size = kernel_size
        self.stride = stride
        self.n_filters = n_filters

        self.in_channels, input_height = (source.shape[0], source.shape[1])

        height = int((input_height - self.kernel_size) / self.stride) + 1

        self.conv_size = height

        w = kwargs.get("w", None)

        error = (
            "Target dimensionality must be (in_channels,"
            "n_filters*conv_size,"
            "kernel_size)"
        )

        if w is None:
            w = torch.rand(
                self.in_channels, self.n_filters * self.conv_size, self.kernel_size
            )
            w = w.to(dtype=w_dtype)
        else:
            assert w.shape == (
                self.in_channels,
                self.n_filters * self.conv_size,
                self.kernel_size,
            ), error
            w = self.cast_dtype_if_needed(w, w_dtype)

        if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
            w = torch.clamp(w, self.wmin, self.wmax)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(kwargs.get("b", None), requires_grad=False)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        """
        Compute pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        # Compute multiplication of pre-activations by connection weights
        # s: batch, ch_in, h_in => s_unfold: batch, ch_in, ch_out * h_out, k
        # w: ch_in, ch_out * h_out, k
        # a_post: batch, ch_in, ch_out * h_out, k => batch, ch_out * h_out (= target.n)

        batch_size = s.shape[0]

        self.s_unfold = (
            s.unfold(-1, self.kernel_size, self.stride)
            .reshape(s.shape[0], self.in_channels, self.conv_size, self.kernel_size)
            .repeat(1, 1, self.n_filters, 1)
        )

        a_post = self.s_unfold.to(self.w.device) * self.w

        return a_post.sum(-1).sum(1).view(batch_size, *self.target.shape)

    def update(self, **kwargs) -> None:
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        """
        Normalize weights so each target neuron has sum of connection weights equal to
        ``self.norm``. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in-place
            # w: ch_in, ch_out * h_out, k
            w = self.w.view(self.w.shape[0] * self.w.shape[1], self.w.shape[2])

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.target.reset_state_variables()


class LocalConnection2D(AbstractConnection):
    """
    Specifies a two-dimensional local connection between one or two population of neurons supporting multi-channel inputs with shape (C, H, W);
    The logic is different from the original LocalConnection implementation (where masks were used with normal dense connections)

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_LocalConnection2D`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]],
        n_filters: int,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        """
        Instantiates a 'LocalConnection2D` object. Source population can be multi-channel.
        Neurons in the post-synaptic population are ordered by receptive field, i.e.,
        if there are `n_conv` neurons in each post-synaptic patch, then the first
        `n_conv` neurons in the post-synaptic population correspond to the first
        receptive field, the second ``n_conv`` to the second receptive field, and so on.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Horizontal and vertical size of convolutional kernels.
        :param stride: Horizontal and vertical stride for convolution.
        :param n_filters: Number of locally connected filters per pre-synaptic region.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """

        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        kernel_size = _pair(kernel_size)
        stride = _pair(stride)

        self.kernel_size = kernel_size
        self.stride = stride
        self.n_filters = n_filters

        self.in_channels, input_height, input_width = (
            source.shape[0],
            source.shape[1],
            source.shape[2],
        )

        height = int((input_height - self.kernel_size[0]) / self.stride[0]) + 1
        width = int((input_width - self.kernel_size[1]) / self.stride[1]) + 1

        self.conv_size = (height, width)
        self.conv_prod = int(np.prod(self.conv_size))
        self.kernel_prod = int(np.prod(kernel_size))

        w = kwargs.get("w", None)

        error = (
            "Target dimensionality must be (in_channels,"
            "n_filters*conv_prod,"
            "kernel_prod)"
        )

        if w is None:
            w = torch.rand(
                self.in_channels, self.n_filters * self.conv_prod, self.kernel_prod
            )
            w = w.to(dtype=w_dtype)
        else:
            assert w.shape == (
                self.in_channels,
                self.n_filters * self.conv_prod,
                self.kernel_prod,
            ), error
            w = self.cast_dtype_if_needed(w, w_dtype)

        if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
            w = torch.clamp(w, self.wmin, self.wmax)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(kwargs.get("b", None), requires_grad=False)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        """
        Compute pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        # Compute multiplication of pre-activations by connection weights
        # s: batch, ch_in, w_in, h_in => s_unfold: batch, ch_in, ch_out * w_out * h_out, k1*k2
        # w: ch_in, ch_out * w_out * h_out, k1*k2
        # a_post: batch, ch_in, ch_out * w_out * h_out, k1*k2 => batch, ch_out * w_out * h_out (= target.n)

        batch_size = s.shape[0]

        self.s_unfold = (
            s.unfold(-2, self.kernel_size[0], self.stride[0])
            .unfold(-2, self.kernel_size[1], self.stride[1])
            .reshape(s.shape[0], self.in_channels, self.conv_prod, self.kernel_prod)
            .repeat(1, 1, self.n_filters, 1)
        )

        a_post = self.s_unfold.to(self.w.device) * self.w

        return a_post.sum(-1).sum(1).view(batch_size, *self.target.shape)

    def update(self, **kwargs) -> None:
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        """
        Normalize weights so each target neuron has sum of connection weights equal to
        ``self.norm``. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in-place
            # w: ch_in, ch_out * w_out * h_out, k1 * k2
            w = self.w.view(self.w.shape[0] * self.w.shape[1], self.w.shape[2])

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.target.reset_state_variables()


class LocalConnection3D(AbstractConnection):
    """
    Specifies a three-dimensional local connection between one or two population of neurons supporting multi-channel inputs with shape (C, H, W, D);
    The logic is different from the original LocalConnection implementation (where masks were used with normal dense connections)

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_LocalConnection3D`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        kernel_size: Union[int, Tuple[int, int, int]],
        stride: Union[int, Tuple[int, int, int]],
        n_filters: int,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        reduction: Optional[callable] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        """
        Instantiates a 'LocalConnection3D` object. Source population can be multi-channel.
        Neurons in the post-synaptic population are ordered by receptive field, i.e.,
        if there are `n_conv` neurons in each post-synaptic patch, then the first
        `n_conv` neurons in the post-synaptic population correspond to the first
        receptive field, the second ``n_conv`` to the second receptive field, and so on.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param kernel_size: Horizontal, vertical, and depth-wise size of convolutional kernels.
        :param stride: Horizontal, vertical, and depth-wise stride for convolution.
        :param n_filters: Number of locally connected filters per pre-synaptic region.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param reduction: Method for reducing parameter updates along the minibatch dimension.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to some rule.
        :param torch.Tensor w: Strengths of synapses.
        :param torch.Tensor b: Target population bias.
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total weight per target neuron normalization constant.
        """

        super().__init__(source, target, nu, reduction, weight_decay, **kwargs)

        kernel_size = _triple(kernel_size)
        stride = _triple(stride)

        self.kernel_size = kernel_size
        self.stride = stride
        self.n_filters = n_filters

        self.in_channels, input_height, input_width, input_depth = (
            source.shape[0],
            source.shape[1],
            source.shape[2],
            source.shape[3],
        )

        height = int((input_height - self.kernel_size[0]) / self.stride[0]) + 1
        width = int((input_width - self.kernel_size[1]) / self.stride[1]) + 1
        depth = int((input_depth - self.kernel_size[2]) / self.stride[2]) + 1

        self.conv_size = (height, width, depth)
        self.conv_prod = int(np.prod(self.conv_size))
        self.kernel_prod = int(np.prod(kernel_size))

        w = kwargs.get("w", None)

        error = (
            "Target dimensionality must be (in_channels,"
            "n_filters*conv_prod,"
            "kernel_prod)"
        )

        if w is None:
            w = torch.rand(
                self.in_channels, self.n_filters * self.conv_prod, self.kernel_prod
            )
            w = w.to(dtype=w_dtype)
        else:
            assert w.shape == (
                self.in_channels,
                self.n_filters * self.conv_prod,
                self.kernel_prod,
            ), error
            w = self.cast_dtype_if_needed(w, w_dtype)

        if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
            w = torch.clamp(w, self.wmin, self.wmax)

        self.w = Parameter(w, requires_grad=False)
        self.b = Parameter(kwargs.get("b", None), requires_grad=False)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        """
        Compute pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        # Compute multiplication of pre-activations by connection weights
        # s: batch, ch_in, w_in, h_in, d_in => s_unfold: batch, ch_in, ch_out * w_out * h_out * d_out, k1*k2*k3
        # w: ch_in, ch_out * w_out * h_out * d_out, k1*k2*k3
        # a_post: batch, ch_in, ch_out * w_out * h_out * d_out, k1*k2*k3 => batch, ch_out * w_out * h_out * d_out (= target.n)

        batch_size = s.shape[0]

        self.s_unfold = (
            s.unfold(-3, self.kernel_size[0], self.stride[0])
            .unfold(-3, self.kernel_size[1], self.stride[1])
            .unfold(-3, self.kernel_size[2], self.stride[2])
            .reshape(s.shape[0], self.in_channels, self.conv_prod, self.kernel_prod)
            .repeat(1, 1, self.n_filters, 1)
        )

        a_post = self.s_unfold.to(self.w.device) * self.w

        return a_post.sum(-1).sum(1).view(batch_size, *self.target.shape)

    def update(self, **kwargs) -> None:
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        """
        Normalize weights so each target neuron has sum of connection weights equal to
        ``self.norm``. Kernels whose weights sum to zero are left unchanged.
        """
        if self.norm is not None:
            # get a view and modify in-place
            # w: ch_in, ch_out * w_out * h_out * d_out, k1*k2*k3
            w = self.w.view(self.w.shape[0] * self.w.shape[1], self.w.shape[2])

            w_sum = w.sum(1, keepdim=True)
            scale = self.norm / w_sum
            scale.masked_fill_(w_sum == 0, 1.0)
            w *= scale

    def reset_state_variables(self) -> None:
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self.target.reset_state_variables()


class MeanFieldConnection(AbstractConnection):
    # language=rst
    """
    A connection between one or two populations of neurons which computes a summary of
    the pre-synaptic population to use as weighted input to the post-synaptic
    population.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_MeanFieldConnection`.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        nu: Optional[Union[float, Sequence[float], Sequence[torch.Tensor]]] = None,
        weight_decay: float = 0.0,
        w_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a :code:`MeanFieldConnection` object.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param nu: Learning rate for both pre- and post-synaptic events. It also
            accepts a pair of tensors to individualize learning rates of each neuron.
            In this case, their shape should be the same size as the connection weights.
        :param weight_decay: Constant multiple to decay weights by on each iteration.
        :param w_dtype: Data type for :code:`w` tensor

        Keyword arguments:

        :param LearningRule update_rule: Modifies connection parameters according to
            some rule.
        :param Union[float, torch.Tensor] w: Strengths of synapses. Can be single value or tensor of size ``target``
        :param Union[float, torch.Tensor] wmin: Minimum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param Union[float, torch.Tensor] wmax: Maximum allowed value(s) on the connection weights. Single value, or
            tensor of same size as w
        :param float norm: Total absolute weight across target neurons. A shared scalar
            weight is counted once per target neuron.
        """
        super().__init__(source, target, nu, weight_decay=weight_decay, **kwargs)

        w = kwargs.get("w", None)
        if w is None:
            if (self.wmin == -np.inf).any() or (self.wmax == np.inf).any():
                w = torch.clamp((torch.randn(1)[0] + 1) / 10, self.wmin, self.wmax)
            else:
                w = self.wmin + ((torch.randn(1)[0] + 1) / 10) * (self.wmax - self.wmin)
            w = w.to(dtype=w_dtype)
        else:
            if (self.wmin != -np.inf).any() or (self.wmax != np.inf).any():
                w = torch.clamp(w, self.wmin, self.wmax)
            w = self.cast_dtype_if_needed(w, w_dtype)
        self.w = Parameter(w, requires_grad=False)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Compute pre-activations given spikes using layer weights.

        :param s: Incoming spikes.
        :return: Incoming spikes multiplied by synaptic weights (with or without
            decaying spike activation).
        """
        # Mean-field pre-activation of each sample, times the connection weights.
        mean = s.float().flatten(1).mean(1)
        return mean.view(-1, *[1] * len(self.target.shape)) * self.w

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        super().update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize absolute weights across target neurons to ``self.norm``, preserving
        signs and scalar or per-target tensor shape. A shared scalar is counted once
        per target neuron. All-zero stored weights remain zero.
        """
        if self.norm is not None:
            total = self.w.abs().sum() * (self.target.n / self.w.numel())
            self.w *= self.norm / total.masked_fill(total == 0, 1)

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()


class SparseConnection(Connection):
    # language=rst
    """
    Specifies sparse synapses between one or two populations of neurons.

    .. deprecated:: 0.4.0
        Removed in 0.5.0. Use
        :py:func:`bindsnet.network.topology.MCC_SparseConnection`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.w = Parameter(self.w.to_sparse(), requires_grad=False)
