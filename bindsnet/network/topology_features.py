import copy
import warnings
import weakref
from abc import ABC, abstractmethod
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import device
from torch.nn import Parameter

import bindsnet.learning
from bindsnet.network.shapes import Dense, Mean
from bindsnet.network.shapes.base import (
    _at_stored,
    _below,
    _BuildOption,
    _check_fit,
    _forbids_a_gap,
    _read_tensor,
    _sorted_sparse,
    _without_zeros,
    change_count,
    spread,
    unchanged,
)
from bindsnet.network.shapes.dense import _too_large


def read_polarity(how) -> Union[bool, torch.Tensor]:
    # language=rst
    """
    The option ``enforce_polarity`` as :code:`False`, :code:`True` or a bool tensor of
    signs.
    """
    if isinstance(how, (np.ndarray, list, tuple)):
        how = torch.as_tensor(how)
    if not isinstance(how, torch.Tensor) and how not in (None, False, True):
        raise TypeError(f"enforce_polarity takes True, False or signs, not {how!r:.60}")
    if not isinstance(how, torch.Tensor) or how.dim() == 0:
        return bool(how)
    if how.dtype != torch.bool:
        raise TypeError(
            "enforce_polarity takes True, False or a bool tensor (True for excitatory), "
            f"not a tensor of {how.dtype}"
        )
    return how


def _is_primed(feature) -> bool:
    return vars(feature).get("is_primed", False)


class AbstractFeature(ABC):
    # language=rst
    """
    Features to operate on signals traversing a connection.
    """

    # How this feature folds in the connection's affine pipeline (see
    # :meth:`MulticompartmentConnection.compute`): ``"mul"`` (elementwise multiply,
    # the default), ``"add"`` or ``"sub"`` (elementwise add/subtract of the value
    # returned by :meth:`compute`), or ``"spikes"`` (:meth:`compute` returns the spikes
    # as they are to meet the weights, once per step; ``defer`` is not read).
    op = "mul"

    # Read once, by :meth:`prime_feature`, which hands them to the learning rule.
    nu = _BuildOption("nu", _is_primed, "set learning_rule.nu of the feature", 2)
    reduction = _BuildOption(
        "reduction", _is_primed, "set learning_rule.reduction of the feature", 2
    )
    decay = _BuildOption("decay", _is_primed, "build the connection with it", 2)

    # Whether :meth:`compute` returns the same value every step until the feature is
    # changed through the connection (learning step, normalize, reset, move) or its
    # :attr:`value` changes. The connection keeps the combined features until then.
    # Features whose value depends on the incoming spikes or is resampled per step must
    # set this to ``False``.
    is_static = True

    # Whether the result of :meth:`compute` follows from :attr:`value` alone. If so, the
    # connection keeps it also through a learning step that leaves ``value`` as it is. A
    # subclass that defines ``compute`` or ``update`` has to say so itself.
    value_only = False

    # True for a feature that needs one value per pair of neurons (the Dense shape).
    dense_only = False

    # A function the connection calls after each step's output is computed.
    defer = None
    # What the connection asks every feature at every step: whether it is a ``Delay``, and
    # whether it makes its parent learn (``Updating``). An attribute that is missing takes
    # ten times as long to ask for.
    _moves = drives_update = False

    # True where the source neuron is excitatory, False where it is inhibitory; None
    # without ``enforce_polarity``. Broadcasts to ``value``.
    positive = None
    _bounds = None
    _limits_seen = None  # see _check_limits
    _used = None  # see normalize
    _held = None  # see Weight.compute
    _places = None  # see stored
    # Those of ``extra_state_tensors`` that hold one state per sample. They may be loaded
    # for another number of samples; a feature that has some keeps the type of its tensors.
    _per_sample = ()
    # The shape of its connection. A feature keeps it, so one that is copied, saved or
    # kept without the connection can still be normalized.
    _shape = Dense()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        def place(name):  # of the class that defines ``name`` for this one
            return next(i for i, c in enumerate(cls.__mro__) if name in c.__dict__)

        if place("value_only") > min(place("compute"), place("update")):
            cls.value_only = False

    @abstractmethod
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        range: Optional[Union[list, tuple]] = None,
        clamp_frequency: Optional[int] = 1,
        norm: Optional[Union[torch.Tensor, float, int]] = None,
        learning_rule: Optional[bindsnet.learning.LearningRule] = None,
        nu: Optional[Union[list, tuple, int, float]] = None,
        reduction: Optional[callable] = None,
        enforce_polarity: Optional[bool] = False,
        decay: float = 0.0,
        parent_feature=None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Instantiates a :code:`Feature` object. Will assign all incoming arguments as class variables

        :param name: Name of the feature
        :param value: Core numeric object for the feature. This parameters function will vary depending on the feature
        :param value_dtype: Data type for :code:`value` tensor
        :param range: Range of acceptable values for the :code:`value` parameter
        :param norm: Value which all values in :code:`value` will sum to. Normalization of values occurs after each
            sample and after the value has been updated by the learning rule (if there is one)
        :param learning_rule: Rule which will modify the :code:`value` after each sample
        :param nu: Learning rate for the learning rule: a number, or a pair for pre- and
            post-synaptic events, of which each may be a tensor with one rate per weight
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension
        :param decay: Fraction of :code:`value` lost at each learning step, with or without a learning rule
        :param parent_feature: Parent feature to inherit :code:`value` from
        :param sparse: Should :code:`value` parameter be sparse tensor or not. The batch shares a
            :code:`[source, target]` value; a :code:`[batch, source, target]` value gives each sample its own.
        :param batch_size: Mini-batch size. Only a sparse :code:`Probability` uses it, to draw for each sample.
        """

        #### Initialize class variables ####
        ## Args ##
        if isinstance(range, (list, tuple)):
            range = [
                torch.as_tensor(r) if isinstance(r, (np.ndarray, list, tuple)) else r
                for r in range
            ]
        if isinstance(value, torch.Tensor):
            if sparse and value.is_sparse and value.dim() > 1:
                value = _without_zeros(value)
                value = value.unsqueeze(0) if value.dim() == 2 else value
            elif value.is_sparse:
                value = value.to_dense()
            if sparse and value.dim() == 0:
                value = value.item()  # the value of every weight
        self.name = name
        self.value = value
        self.range = [-1.0, 1.0] if range is None else range
        self.clamp_frequency = clamp_frequency
        self.norm = norm
        self.learning_rule = learning_rule
        self.nu = nu
        self.reduction = reduction
        self.decay = decay
        self.parent_feature = parent_feature
        self.sparse = sparse
        self.batch_size = batch_size
        self.kwargs = kwargs

        self.value_dtype = value_dtype

        ## Backend ##
        self.is_primed = False

        #### Assertions ####
        # Assert correct instance of feature values
        assert isinstance(name, str), "Feature {0}'s name should be of type str".format(
            name
        )
        assert value is None or isinstance(
            value, (torch.Tensor, float, int)
        ), "Feature {0} should be of type float, int, or torch.Tensor, not {1}".format(
            name, type(value)
        )
        assert norm is None or isinstance(
            norm, (torch.Tensor, float, int)
        ), "Feature {0}'s norm should be of type float, int, or torch.Tensor, not {1}".format(
            name, type(norm)
        )
        # Note: DO NOT move to global; cyclical dependency
        from ..learning.MCC_learning import multicompartment_rule

        if learning_rule is not None:
            self.learning_rule = multicompartment_rule(learning_rule)
        assert nu is None or isinstance(
            nu, (list, tuple, float, int)
        ), "Feature {0}'s nu should be a number or a pair, not {1}".format(
            name, type(nu)
        )
        assert reduction is None or callable(
            reduction
        ), "Feature {0}'s reduction should be callable, not {1}".format(
            name, type(reduction)
        )
        assert decay is None or isinstance(
            decay, float
        ), "Feature {0}'s decay should be of type float, not {1}".format(
            name, type(decay)
        )
        if decay and not 0 <= decay <= 1:
            raise ValueError(
                f"feature {name!r}: decay takes the fraction that a value loses at each "
                f"step, from 0 to 1, not {decay}"
            )

        self.assert_valid_range()
        if value is None:
            return

        self.assert_feature_in_range()
        if isinstance(value, torch.Tensor):
            self.value = self._stored_form(
                self.cast_dtype_if_needed(self.value, value_dtype)
            )

    def _stored_form(self, value: torch.Tensor) -> torch.Tensor:
        # A sparse feature keeps ``[copies, source, target]``: one copy shared by the
        # batch, or one per sample.
        if not self.sparse:
            return value
        if value.dim() == 2:
            value = value.unsqueeze(0)
        return _without_zeros(value)  # a change of type may have made some

    @staticmethod
    def cast_dtype_if_needed(value, value_dtype):
        if value.dtype != value_dtype:
            warnings.warn(
                f"Provided value has data type {value.dtype} but parameter w_dtype is {value_dtype}"
            )
            return value.to(dtype=value_dtype)
        else:
            return value

    def _may_learn(self) -> bool:
        # language=rst
        """
        Whether a learning step may change the result of :meth:`compute`.
        """
        owner = self
        while owner.parent_feature is not None:
            owner = owner.parent_feature
        fixed = self.value_only and owner.value_only
        no_rule = bindsnet.learning.MCC_learning.NoOp
        return not (fixed and type(owner.learning_rule) is no_rule)

    @property
    def connection(self):
        # language=rst
        """
        The connection this feature was placed in; None before. The feature does not keep
        it alive: with a reference both ways, a deleted network would hold its memory
        until Python next looks for cycles.
        """
        held = self.__dict__.get("_connection")
        return None if held is None else held()

    @connection.setter
    def connection(self, connection) -> None:
        self._connection = None if connection is None else weakref.ref(connection)

    def __getstate__(self) -> dict:
        # A change count means nothing in a copy, and the copied connection ties its
        # features to itself.
        skip = ("_used", "_bounds", "_limits_seen", "_held", "_places", "_connection")
        skip += ("_bounded",)
        return {k: v for k, v in self.__dict__.items() if k not in skip}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        rule = state.get("learning_rule")
        if isinstance(rule, bindsnet.learning.MCC_learning.NoOp):
            # It does not keep its feature, see there.
            if rule.feature is not None:  # of the feature that ``copy.copy`` was given
                self.learning_rule = rule = copy.copy(rule)
            rule.feature = self

    def __deepcopy__(self, memo: dict):
        value = self.__dict__.get("value")
        if isinstance(value, Parameter) and value.is_sparse:
            # torch cannot copy a sparse ``Parameter``, only the tensor in it.
            twin = Parameter(value.detach().clone(), requires_grad=value.requires_grad)
            memo[id(value)] = twin
        memo[id(self)] = new = type(self).__new__(type(self))
        new.__setstate__(copy.deepcopy(self.__getstate__(), memo))
        return new

    ### The value, as learning rules and the connection use it ###

    def __getattr__(self, name):
        # Called only for what is not found: a linked feature has no value of its own.
        parent = self.__dict__.get("parent_feature")
        if name == "value" and parent is not None:
            return parent.value
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    @property
    def entries(self) -> torch.Tensor:
        # language=rst
        """
        The writable numbers of :attr:`value`: the tensor itself, or for a sparse value
        its stored entries. What a sparse value does not store never changes.
        """
        return self.value._values() if self.value.is_sparse else self.value

    @property
    def stored(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        # language=rst
        """
        Source and target index of each stored entry of a sparse value, else None.
        """
        value = self.value
        if not value.is_sparse:
            return None
        # A rule asks several times a step, and the two views cost more than some products.
        # As long as they are held, no other index matrix can lie at the same address.
        indices = value._indices()
        key = indices.device, indices.data_ptr(), indices.size(1), indices.stride()
        if self._places is None or self._places[0] != key:
            self._places = key, tuple(indices[1:])
        return self._places[1]

    @property
    def bounds(self) -> tuple:
        # language=rst
        """
        Lowest and highest allowed :attr:`entries`: the range, and 0 on the side that
        the sign of the source neuron forbids. ``(None, None)`` if nothing is forbidden.
        """
        (low, high), sign, kept = self.range, self.positive, self._bounds
        if (
            kept is None
            or not unchanged(low, *kept[0])
            or not unchanged(high, *kept[1])
            or kept[2] is not sign
        ):
            made_from = [(r, change_count(r)) for r in (low, high)]
            kept = self._bounds = (*made_from, sign, *self._make_bounds())
        low, high = kept[3:]
        if self.value.is_sparse and isinstance(low, torch.Tensor):
            # Not kept: loading or assigning a value may change which entries are stored.
            shape, stored = self.value.shape[1:], self.stored
            low, high = low.expand(shape)[stored], high.expand(shape)[stored]
        return low, high

    def _check_limits(self, low, high) -> None:
        # Looks again only when a limit was changed: a look makes a GPU wait.
        kept = self._limits_seen
        if kept and unchanged(low, *kept[0]) and unchanged(high, *kept[1]):
            return
        for r in (low, high):
            _check_fit(f"feature {self.name!r}: a limit", r, self.value.shape)
        ends = (-np.inf if low is None else low, np.inf if high is None else high)
        if not _below(*ends):
            raise ValueError(
                f"feature {self.name!r}: the lower limit of a weight is above its upper "
                "limit, or one of them is not a number"
            )
        self._limits_seen = [(r, change_count(r)) for r in (low, high)]

    def _limits_to_save(self) -> dict:
        ends = zip(("low", "high"), self.range, (-np.inf, np.inf), strict=True)
        # A number keeps the digits it has in Python.
        return {
            name: (
                r
                if isinstance(r, torch.Tensor)
                else torch.tensor(end if r is None else r, dtype=torch.float64)
            )
            for name, r, end in ends
        }

    def _load_limits(self, limits: list) -> None:
        # The limits of a file go with its learning rule, as in the older classes.
        for r in limits:
            _check_fit(
                f"feature {self.name!r}: a limit in the file", r, self.value.shape
            )
        device = self.value.device
        now = self._limits_to_save().values()
        pairs = [(a.to(device), b.to(device)) for a, b in zip(limits, now)]
        if all(_below(a, b) and _below(b, a) for a, b in pairs):
            return
        warnings.warn(
            f"feature {self.name!r}: the file holds other limits than this connection. "
            "The file's limits are used."
        )
        self.range = [r.clone().to(device) if r.dim() else r.item() for r in limits]

    def _make_bounds(self) -> tuple:
        low, high = self.range
        self._check_limits(low, high)
        numbers = not any(isinstance(r, torch.Tensor) for r in (low, high))
        if numbers and self.positive is None:
            unlimited = low in (None, -np.inf) and high in (None, np.inf)
            return (None, None) if unlimited else (low, high)
        value = self.value
        low, high = (
            torch.as_tensor(r, dtype=value.dtype, device=value.device)
            for r in (-np.inf if low is None else low, np.inf if high is None else high)
        )
        if self.positive is not None:
            low = torch.where(self.positive, low.clamp(min=0), low)
            high = torch.where(self.positive, high, high.clamp(max=0))
        return low, high

    def fix_signs(self, topology, how: Union[bool, torch.Tensor] = True) -> None:
        # language=rst
        """
        Give every source neuron one sign, and set its weights of the other sign to 0.

        :param topology: The shape of the connection, which knows the source neuron of
            each weight.
        :param how: :code:`True` takes the sign of the sum of a neuron's weights; a bool
            tensor gives the signs.
        """
        if self.value.is_sparse:
            raise ValueError("enforce_polarity isn't supported for sparse tensors")
        how = read_polarity(how)
        if isinstance(how, torch.Tensor):
            how = how.to(self.value.device)
            form, shape = tuple(topology.param_shape), tuple(self.value.shape)
            try:
                if how.dim() < len(form):
                    raise RuntimeError("one list could be per source or per target")
                torch.broadcast_to(how, shape)
            except RuntimeError as e:
                raise ValueError(
                    f"signs of shape {tuple(how.shape)} do not fit weights of shape "
                    f"{shape}: give one per weight, or one per source neuron as "
                    f"[source, 1]"
                ) from e
        else:
            how = topology.source_positive(self.value)
        self.positive = how
        self.value.masked_fill_(torch.where(how, self.value < 0, self.value > 0), 0)

    def mask_(self, mask: torch.Tensor) -> None:
        # language=rst
        """
        Set the values where ``mask`` is :code:`True` to 0, in place.
        """
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            kind = getattr(mask, "dtype", type(mask).__name__)
            raise TypeError(f"feature {self.name!r}: a mask takes bools, not {kind}")
        stored = self.stored
        if stored is not None:
            _check_fit(f"feature {self.name!r}: a mask", mask, self.value.shape[1:])
            mask = spread(mask, self.value.shape[1:])[stored]
        try:
            self.entries.masked_fill_(mask, 0)
        except RuntimeError:
            _check_fit(f"feature {self.name!r}: a mask", mask, self.value.shape)
            raise

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Reset the feature between samples or episodes. Features that hold no
        state of their own inherit this, which forwards the reset to the
        feature's learning rule; a feature with its own state overrides it and
        calls ``super()`` first.
        """

        if self.learning_rule:
            self.learning_rule.reset_state_variables()

    @abstractmethod
    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # language=rst
        """
        Return this feature's ``[source.n, target.n]`` value, given pre-synaptic
        spikes ``s`` of shape ``[batch, source.n]``. How the value folds into the
        connection is set by :attr:`op` -- a multiplicative factor (``"mul"``, the
        default), or an additive/subtractive offset (``"add"``/``"sub"``). With
        ``"spikes"`` it is given the spikes in the form the connection was, and returns
        what is to meet the weights in their place.
        """
        pass

    def prime_feature(self, connection, device, **kwargs) -> None:
        # language=rst
        """
        Prepares a feature after it has been placed in a connection. This takes care of learning rules, feature
        value initialization, and asserting that features have proper shape. Should occur after primary constructor.
        """

        # Check if feature is already primed
        if self.is_primed:
            held = self.connection
            if connection is not held:
                how = self._rewrites
                placed = held is not None and any(self is f for f in held.pipeline)
                # A learning rule stays with the layers it was built for.
                if self._learns or (how and placed):
                    raise ValueError(
                        f"feature {self.name!r} {how} in another connection already: "
                        "make a new feature for each"
                    )
                self._check_shape(connection.topology)
                if how:  # taken out of its connection, or that one is gone
                    self.connection = connection
            return
        self.is_primed = True
        self.connection = connection
        self._shape = topology = connection.topology
        self._check_supported(topology)

        # Check if feature is a child feature
        if self.parent_feature is not None:
            if self.value is not None or self._learns:
                warnings.warn(
                    f"feature {self.name!r} takes its value from "
                    f"{self.parent_feature.name!r}; the value and the learning rule of "
                    "its own have no effect"
                )
            self.link(self.parent_feature)
            return

        #### Initialize feature value ####
        if self.value is None:
            # This should be defined per the sub-class
            self.value = self._stored_form(self.initialize_value())
        elif isinstance(self.value, (int, float)):
            # A plain number is the value of every weight.
            number, dtype = float(self.value), self.value_dtype
            held = torch.tensor(number, dtype=torch.float64).to(dtype)
            if not (held.is_floating_point() or held.is_complex() or held == number):
                raise ValueError(
                    f"feature {self.name!r}: {dtype} cannot hold the value {number}"
                )
            self.value = self._stored_form(held.expand(self._full_form()).clone())
        self._check_shape(topology)

        # Parameterize and send to proper device
        # Note: Floating is used here to avoid dtype conflicts
        options = {**self.kwargs, **kwargs}
        polarity = read_polarity(
            options.pop("enforce_polarity", getattr(self, "enforce_polarity", None))
        )
        signed = polarity is not False
        if signed:  # a copy: the caller's weights keep their signs
            self.value = spread(self.value, topology.param_shape).clone()
        self.value = Parameter(self.value, requires_grad=False).to(device)
        self.range = [
            r.to(device) if isinstance(r, torch.Tensor) else r for r in self.range
        ]
        if signed:
            self.fix_signs(topology, polarity)

        self.norm = self._read_norm(self.norm, device)

        ##### Initialize learning rule #####
        from ..learning.MCC_learning import _unread_options, multicompartment_rule

        rule = multicompartment_rule(self.learning_rule)
        unread = _unread_options(rule, self.kwargs)
        if unread:
            warnings.warn(
                f"feature {self.name!r}: {unread} is an option of neither the feature nor "
                f"its learning rule, {rule.__name__}, and has no effect"
            )
        # Rule-specific options given to the feature (e.g. ``x_tar``, ``mu``,
        # ``tc_plus``) are forwarded to the rule; connection-level kwargs win.
        self.learning_rule = rule(
            connection=connection,
            feature_value=self.value,
            range=self.range,
            nu=self.nu,
            reduction=self.reduction,
            decay=self.decay,
            feature=self,
            **options,
        )
        # Also when the rule did not pass ``feature`` on: it then sees every change here.
        self.learning_rule.feature = self

        #### Recycle unnecessary variables ####
        del self.nu, self.reduction, self.decay

    @property
    def _learns(self) -> bool:
        # language=rst
        """
        Whether this feature has a learning rule that changes its value.
        """
        rule = self.learning_rule
        if rule is None:
            return False
        from ..learning.MCC_learning import NoOp

        return not (rule is NoOp or type(rule) is NoOp)

    @property
    def _rewrites(self) -> Optional[str]:
        # language=rst
        """
        What a step does to the value of this feature, in a word for an error message;
        None if it leaves the value alone. In two places it would do so twice per step.
        """
        if self._learns:
            return "learns"
        # ``decay`` without a learning rule
        return "decays" if getattr(self.learning_rule, "decay", 1.0) != 1.0 else None

    def _read_norm(self, norm, device):
        # language=rst
        """
        ``norm`` as :meth:`normalize` takes it: None, a number, or a tensor on ``device``.
        Raises for what is not a number of 0 or more for each normalized group.
        """
        if norm is None:
            return None
        given = _read_tensor("norm", norm, device=device)
        if not (given.isfinite() & (given >= 0)).all():
            raise ValueError(
                f"feature {self.name!r}: norm takes finite numbers of 0 or more, the sum "
                "of the absolute weights"
            )
        if not given.dim() and not isinstance(norm, torch.Tensor):
            return norm
        # On the meta device: only the shape is worked out, nothing is allocated.
        topology = self._shape
        groups = topology.abs_sum(torch.empty(topology.param_shape, device="meta"))
        try:
            given.expand(groups.shape)
        except RuntimeError as e:
            raise ValueError(
                f"feature {self.name!r}: norm of shape {tuple(given.shape)} does not give "
                f"one number per normalized group, {tuple(groups.shape)}"
            ) from e
        return given

    def initialize_value(self) -> torch.Tensor:
        # language=rst
        """
        The value of a feature that was given none, in the form of the weights,
        ``self.connection.topology.param_shape``, and of type ``self.value_dtype``.
        """
        raise ValueError(f"feature {self.name!r} ({type(self).__name__}) needs a value")

    def _full_form(self) -> tuple:
        # The form of a value that is made here with one number for every weight.
        topology, pipeline = self._shape, self.connection.pipeline
        if topology._large and any(getattr(f, "sparse", False) for f in pipeline):
            raise ValueError(
                f"feature {self.name!r}: one number for every pair of "
                f"{topology.source.n} and {topology.target.n} neurons is too much for "
                "a connection with a sparse feature. Give a sparse matrix of the "
                "synapses, or, for one number that is the same for all and does not "
                "learn, torch.tensor(number) without sparse=True"
            )
        return topology.param_shape

    def _draw(self, device=None) -> torch.Tensor:
        # Starting values from [0, 1). They are drawn in torch's default type and then
        # converted, so one seed starts from the same numbers in every ``value_dtype``.
        if not self.value_dtype.is_floating_point:
            raise ValueError(
                f"feature {self.name!r} ({type(self).__name__}) was given no value, and "
                "random starting values from 0 to 1 need a floating-point type, not "
                f"{self.value_dtype}"
            )
        return torch.rand(self._full_form(), device=device).to(self.value_dtype)

    def _refuse(self, topology, why: str) -> None:
        raise ValueError(
            f"feature {self.name!r} ({type(self).__name__}) cannot be used on a "
            f"{type(topology).__name__} connection: {why}"
        )

    def _check_supported(self, topology) -> None:
        # Raises for a feature that has no meaning on this connection shape.
        from ..learning.MCC_learning import NoOp

        if topology.param_shape is None:
            self._refuse(topology, "the shape has no weights")
        if not isinstance(topology, Dense):
            if self.sparse:
                self._refuse(topology, "only Dense weights can be stored sparse")
            if self.dense_only:
                self._refuse(topology, "it needs one value per pair of neurons")
        if not topology.learns:
            if self.learning_rule not in (None, NoOp):
                self._refuse(topology, "no learning rule works on this shape")
            if read_polarity(getattr(self, "enforce_polarity", None)) is not False:
                self._refuse(
                    topology, "its weights have no source neuron to give a sign"
                )

    def _check_shape(self, topology) -> None:
        # One value per weight, or one set of them per sample; or, for a value that does
        # not learn, fewer: one number, or one per target neuron. What a class with its own
        # ``compute`` keeps in ``value`` is its own affair.
        if not self.value_only:
            return
        shape, want = tuple(self.value.shape), topology.param_shape
        few = not self._learns and (
            len(shape) < 2
            and (self.value.numel() == 1 or (len(want) == 2 and shape == want[1:]))
        )
        exact = shape == want and not self.value.is_sparse
        if not (exact or few or shape[1:] == want):
            raise ValueError(
                f"feature {self.name!r} has a value of shape {shape}; a "
                f"{type(topology).__name__} connection of this size needs {want}, or "
                "that with a batch dimension in front"
            )
        if self.norm is not None and few and not exact:
            raise ValueError(
                f"feature {self.name!r}: norm needs one value per weight, not {shape}"
            )

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute feature's update rule
        """

        self.learning_rule.update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize feature so each target neuron has a sum of absolute feature values
        equal to ``self.norm``. (Which values are summed belongs to the connection's
        shape, see ``Topology.abs_sum``.)
        """

        if self.norm is None:
            return
        value = self.value
        if value.is_sparse:
            place, entries = value._indices(), value._values()
            # Entries that learning took to 0 are left out of the sum: with them, torch
            # adds the others in another order, and the last digit changes. Looking for
            # them makes a GPU wait, so it is done only if something else has written to
            # the value since the last time.
            count, kept = change_count(value), self._used
            if None in (count, kept) or kept[0] is not value or kept[1] != count:
                used = entries.nonzero().squeeze(1)
                used = None if len(used) == len(entries) else used
                kept = (value, None, used, place if used is None else place[:, used])
            used = kept[2]
            total = torch.sparse_coo_tensor(
                kept[3],
                (entries if used is None else entries[used]).abs(),
                value.shape,
                is_coalesced=True,
                check_invariants=False,
            )
            total = total.sum(1).to_dense()  # [copies, target.n]
            entries.mul_(self._scale(total)[place[0], place[2]])
            self._used = (value, change_count(value), *kept[2:])
        else:
            value.mul_(self._scale(self._shape.abs_sum(value)))

    def _scale(self, total: torch.Tensor) -> torch.Tensor:
        # What brings sums of absolute values to ``norm``. A sum so small that the factor
        # is more than its type holds counts as 0: the factor was infinite, and 0 times
        # it not a number.
        total[total <= self.norm * (2 / torch.finfo(total.dtype).max)] = 1.0
        return self.norm / total

    def link(self, parent_feature) -> None:
        # language=rst
        """
        Allow two features to share tensor values
        """

        valid_features = (Probability, Weight, Bias, Intensity)

        assert isinstance(self, valid_features), f"A {self} cannot use feature linking"
        assert isinstance(
            parent_feature, valid_features
        ), f"A {parent_feature} cannot use feature linking"
        assert self.is_primed, f"Prime feature before linking: {self}"
        assert parent_feature.is_primed, (
            f"Prime parent feature before linking: {parent_feature.name!r} must come "
            f"before {self.name!r} in the pipeline"
        )

        # Note: DO NOT move NoOp to global; cyclical dependency
        from ..learning.MCC_learning import NoOp

        # Read the parent's value from now on (__getattr__), and disable learning here.
        self.parent_feature = parent_feature
        self.__dict__.pop("value", None)
        self.learning_rule = NoOp()
        if self.connection is not None:
            self._check_shape(self.connection.topology)

    def assert_valid_range(self):
        # language=rst
        """
        Default range verifier (within [-1, +1])
        """

        r = self.range

        ## Check dtype ##
        assert isinstance(
            self.range, (list, tuple)
        ), f"Invalid range for feature {self.name}: range should be a list or tuple, not {type(self.range)}"
        assert (
            len(r) == 2
        ), f"Invalid range for feature {self.name}: range should have a length of 2"

        ## Check min/max relation ##
        if isinstance(r[0], torch.Tensor) or isinstance(r[1], torch.Tensor):
            assert _below(
                *r
            ), f"Invalid range for feature {self.name}: a min is larger than an adjacent max"
        else:
            assert (
                r[0] <= r[1]
            ), f"Invalid range for feature {self.name}: the min value is larger than the max value"

    # True where ``range`` says nothing about a value; None if nowhere.
    _range_free = None

    def assert_feature_in_range(self):
        r = self.range
        f = self.value

        if isinstance(f, torch.Tensor) and f.is_sparse:
            assert not _forbids_a_gap(*r, f), (
                f"Feature out of range for {self.name}: a weight that is not stored is "
                f"0, not in [{r[0]}, {r[1]}]"
            )
            r, f = [_at_stored(x, f) for x in r], f._values()

        free = self._range_free
        if isinstance(f, torch.Tensor) and free is not None:
            if f.shape[f.dim() - free.dim() :] == free.shape:
                f = torch.where(free.to(f.device), r[0], f)

        if isinstance(r[0], torch.Tensor) or isinstance(f, torch.Tensor):
            assert (
                f >= r[0]
            ).all(), f"Feature out of range for {self.name}: Features values not in [{r[0]}, {r[1]}]"
        else:
            assert (
                f >= r[0]
            ), f"Feature out of range for {self.name}: Features values not in [{r[0]}, {r[1]}]"

        if isinstance(r[1], torch.Tensor) or isinstance(f, torch.Tensor):
            assert (
                f <= r[1]
            ).all(), f"Feature out of range for {self.name}: Features values not in [{r[0]}, {r[1]}]"
        else:
            assert (
                f <= r[1]
            ), f"Feature out of range for {self.name}: Features values not in [{r[0]}, {r[1]}]"


class Probability(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        range: Optional[Sequence[float]] = None,
        norm: Optional[Union[torch.Tensor, float, int]] = None,
        learning_rule: Optional[bindsnet.learning.LearningRule] = None,
        nu: Optional[Union[list, tuple]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        parent_feature=None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Will run a bernoulli trial using :code:`value` to determine if a signal will successfully traverse the synapse

        :param name: Name of the feature
        :param value: Number(s) in [0, 1] which represent the probability of a signal traversing a synapse. Tensor values
            assume that probabilities will be matched to adjacent synapses in the connection. Scalars will be applied to
            all synapses.
        :param value_dtype: Data type for :code:`value` tensor
        :param range: Range of acceptable values for the :code:`value` parameter. Should be in [0, 1]
        :param norm: Value which all values in :code:`value` will sum to. Normalization of values occurs after each sample
            and after the value has been updated by the learning rule (if there is one)
        :param learning_rule: Rule which will modify the :code:`value` after each sample
        :param nu: Learning rate for the learning rule: a number, or a pair for pre- and
            post-synaptic events, of which each may be a tensor with one rate per weight
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension
        :param decay: Fraction of :code:`value` lost at each learning step, with or without a learning rule
        :param parent_feature: Parent feature to inherit :code:`value` from
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        ### Assertions ###
        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            range=[0, 1] if range is None else range,
            norm=norm,
            learning_rule=learning_rule,
            nu=nu,
            reduction=reduction,
            decay=decay,
            parent_feature=parent_feature,
            sparse=sparse,
            batch_size=batch_size,
        )

    def sparse_bernoulli(self):
        # A value shared by the batch is drawn from once for each sample.
        draws = self.batch_size if self.value.size(0) == 1 else 1
        values = torch.bernoulli(self.value.values().repeat(draws))
        hits = values.nonzero().squeeze(1)
        indices = self.value.indices()[:, hits % self.value._nnz()]
        if draws > 1:
            indices[0] = hits // self.value._nnz()
        size = (self.value.size(0) * draws, *self.value.shape[1:])
        return _sorted_sparse(indices, values[hits], size)

    # Resampled every step; never cacheable.
    is_static = False
    value_only = True

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Factor: a fresh Bernoulli draw each step (resampled, never cached).
        if self.sparse:
            return self.sparse_bernoulli()
        return torch.bernoulli(self.value)

    def initialize_value(self) -> torch.Tensor:
        draw = self._draw(self.connection.device)
        return torch.clamp(draw, self.range[0], self.range[1])

    def assert_valid_range(self):
        super().assert_valid_range()

        r = self.range

        ## Check min greater than 0 ##
        if isinstance(r[0], torch.Tensor):
            assert (
                r[0] >= 0
            ).all(), (
                f"Invalid range for feature {self.name}: a min value is less than 0"
            )
        elif isinstance(r[0], (float, int)):
            assert (
                r[0] >= 0
            ), f"Invalid range for feature {self.name}: the min value is less than 0"
        else:
            assert (
                False
            ), f"Invalid range for feature {self.name}: the min value must be of type torch.Tensor, float, or int"


class Mask(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Boolean mask which determines whether or not signals are allowed to traverse certain synapses.

        :param name: Name of the feature
        :param value: Boolean mask. :code:`True` means a signal can pass, :code:`False` means the synapse is impassable
        :param sparse: Keeps a sparse matrix as it is if it is too large for a full one
            (``shapes.dense.LARGEST_DENSE``). Any other mask is stored dense.
        :param batch_size: Mini-batch size.
        """

        ### Assertions ###
        if isinstance(value, torch.Tensor):
            assert (
                value.dtype == torch.bool
            ), "Mask must be of type bool, not {}".format(value.dtype)
        elif value is not None:
            assert isinstance(value, bool), "Mask must be of type bool, not {}".format(
                type(value)
            )

            # Send boolean to tensor (priming wont work if it's not a tensor)
            value = torch.tensor(value)
        if isinstance(value, torch.Tensor) and value.is_sparse:
            value = value if sparse and _too_large(value.numel()) else value.to_dense()

        super().__init__(
            name=name,
            value=value,
            value_dtype=torch.bool,
            sparse=sparse,
            batch_size=batch_size,
        )

    is_static = True
    value_only = True

    def compute(self, s) -> torch.Tensor:
        return self.value

    def initialize_value(self) -> torch.Tensor:
        return torch.rand(self._full_form()) > 0.99

    def _stored_form(self, value: torch.Tensor) -> torch.Tensor:
        return value  # as ``__init__`` leaves it, also with ``sparse=True``


class MeanField(AbstractFeature):
    # language=rst
    """
    Mean-field input: every spike of a sample is replaced by the mean of that sample's
    spikes, and the other features act as always. On a dense connection the output is
    ``mean(s[b]) * W.sum(0)``. Its place in the pipeline does not matter. Learning rules
    still read the layers' own spikes and traces.

    (``MCC_MeanFieldConnection`` has one weight per target instead of a sum of them.)
    """

    op = "mean"
    is_static = True
    value_only = True

    def __init__(self, name: str = "mean_field") -> None:
        # language=rst
        """
        :param name: Name of the feature.
        """
        super().__init__(name=name)

    def compute(self, s) -> None:
        # The connection takes the mean of the spikes; there is no factor to give.
        return None

    def initialize_value(self) -> torch.Tensor:
        return torch.ones(1)  # a placeholder

    def _check_shape(self, topology) -> None:
        pass

    def _check_supported(self, topology) -> None:
        super()._check_supported(topology)
        if isinstance(topology, Mean):
            self._refuse(topology, "this shape already takes the mean of the spikes")


class ShortTermPlasticity(AbstractFeature):
    # language=rst
    """
    Synapses that tire with use and recover, and that strengthen for a short time, after
    `(Tsodyks, Pawelzik & Markram 1998) <https://doi.org/10.1162/089976698300017502>`_,
    eqs. 2.1 to 2.3, with an inactivation that takes no time. The first without the second,
    ``tc_facil=0``, is eq. 2 of `(Tsodyks & Markram 1997)
    <https://doi.org/10.1073/pnas.94.2.719>`_.

    Each source neuron has resources :math:`x`, 1 at rest, and uses the share :math:`u`
    of them at a spike:

    .. math::

        \\dot u = -\\frac{u}{\\tau_{facil}} + U (1 - u^-)\\, \\delta(t - t_{sp}),
        \\qquad \\dot x = \\frac{1 - x}{\\tau_{rec}} - u^+ x^-\\, \\delta(t - t_{sp})

    with :math:`u^-, x^-` the values just before a spike and :math:`u^+` the one just
    after. The spike arrives with the size :math:`u^+ x^-`. So the first one after a rest
    arrives as ``U`` times the weight: a weight is what a spike would cause that uses all
    resources (:math:`A_{SE}` of the papers). A model with a ``u`` that rests at ``U`` and
    releases with the value before its jump (Maass & Markram 2002) gives the same sizes.

    Between spikes the two follow their exponentials, up to the rounding of ``float32``,
    whatever ``dt`` is. They are kept for each sample and each source neuron, so all
    synapses of a neuron in this connection are alike. A connection to another target layer
    may have others. The state is that of the spikes that have arrived, or of those that
    were fired if a ``Delay`` gives every synapse its own delay. It ends with
    ``reset_state_variables``, with another number of samples, and when the feature is put
    into a pipeline, not with a run.

    Its place in the pipeline does not matter, and two of them multiply. What the other
    features add, such as a ``Bias``, is not scaled. Learning rules still read the layers'
    own spikes and traces.
    """

    op = "spikes"
    _rewrites = "keeps state"
    _per_sample = ("depleted", "u")  # ``[batch, *source.shape]``, always in ``float32``

    def __init__(
        self,
        name: str,
        *,
        U: Union[torch.Tensor, float],
        tc_rec: Union[torch.Tensor, float],
        tc_facil: Union[torch.Tensor, float],
    ) -> None:
        # language=rst
        """
        Every parameter is one number, or a tensor in the shape of the source layer. None
        has a default, for they differ from synapse to synapse: 0.5, 800 and 0 for one that
        tires, 0.03, 130 and 530 for one that strengthens (Fig. 1 of the 1998 paper).

        :param name: Name of the feature.
        :param U: Share of the resources that the first spike uses, above 0 and up to 1.
        :param tc_rec: Time constant of the recovery of the resources, in ms; 0 for
            resources that are always full.
        :param tc_facil: Time constant of the decay of ``u``, in ms; 0 for no
            strengthening.
        """
        self.name = name
        self.value, self.tc_rec, self.tc_facil = (
            _read_tensor(key, given, dtype=torch.float32).detach().clone()
            for key, given in (("U", U), ("tc_rec", tc_rec), ("tc_facil", tc_facil))
        )
        self._check_values()
        super().__init__(name=name, value=self.value, range=[0.0, 1.0])

    @property
    def U(self) -> torch.Tensor:
        # language=rst
        """
        :math:`U`, the :attr:`value` of this feature. Like ``tc_rec`` and ``tc_facil`` it may
        be set at any time.
        """
        return self.value

    @U.setter
    def U(self, U: Union[torch.Tensor, float]) -> None:
        now = self.value
        self.value = _read_tensor("U", U, dtype=now.dtype, device=now.device).clone()

    @property
    def resources(self) -> torch.Tensor:
        # language=rst
        """
        :math:`x`, the share of the resources that is ready, ``[batch, *source.shape]``.
        """
        return 1 - self.depleted

    def compute(self, s) -> torch.Tensor:
        # language=rst
        """
        The spikes of one step as they arrive, ``[batch, *source.shape]``. Activity that is
        not 0 or 1 counts as one spike of that size.
        """
        if s.shape != self.depleted.shape:
            s = self._in_source_form(s)
        lost_x, lost_u = self._lost()
        spikes = s.dtype == torch.bool
        fired = (s if spikes else s != 0).float()  # once: a bool is slow to multiply
        u = self.value.float() * fired  # the jump of a ``u`` of 0
        released = u
        if lost_u is not None:
            before = torch.addcmul(self.u, self.u, lost_u, value=-1)
            u = before + u * (1 - before)
            released = u * fired
        # The share that is used up is kept, and not what is left: it only decays, and
        # small numbers have more digits than those close to 1.
        depleted = torch.addcmul(self.depleted, self.depleted, lost_x, value=-1)
        released = released * (1 - depleted)
        # New tensors, so that a run in inference mode can be followed by one outside.
        self.depleted, self.u = depleted + released, u
        return released if spikes else released * s

    def _in_source_form(self, s) -> torch.Tensor:
        shape = self.depleted.shape[1:]
        if s.dim() < 2 or s.shape[1:].numel() != shape.numel():
            raise ValueError(
                f"feature {self.name!r}: activity of shape {tuple(s.shape)} from a source "
                f"layer of shape {tuple(shape)}"
            )
        if len(s) != len(self.depleted):
            self._rest(len(s), shape)
        return s.reshape(len(s), *shape)

    def _lost(self) -> tuple:
        # The share of the missing resources and of ``u`` that a step takes away,
        # 1 - exp(-dt / tc); None for a ``u`` that is gone within a step. A product with
        # exp(-dt / tc) would be off by up to 3e-8 to the same side at every step, which
        # adds up when ``dt`` is small. Worked out on the CPU, so that every device takes
        # the same numbers.
        dt, held = self.connection.dt, self._held
        if dt is None:
            raise RuntimeError(
                f"feature {self.name!r} needs the time step: add the connection to a "
                "Network, or set connection.dt"
            )
        now = self.value, self.tc_rec, self.tc_facil
        if (
            held is None
            or held[0] != dt
            or not all(unchanged(x, *was) for x, was in zip(now, held[1]))
        ):
            device = self.value.device
            for key in ("tc_rec", "tc_facil"):  # which may have been set to a number
                given = getattr(self, key)
                x = _read_tensor(key, given, dtype=torch.float32, device=device)
                setattr(self, key, x)
            self._check_values()
            self._check_shape(self.connection.topology)
            now = self.value, self.tc_rec, self.tc_facil
            rec, facil = (
                -torch.expm1(-float(dt) / tc.double().cpu()).float() for tc in now[1:]
            )
            lost = rec.to(device), None if (facil == 1).all() else facil.to(device)
            self._held = held = dt, [(x, change_count(x)) for x in now], lost
        return held[2]

    def _rest(self, batch_size: int, shape: tuple) -> None:
        self.depleted, self.u = (
            torch.zeros(batch_size, *shape, device=self.value.device) for _ in range(2)
        )

    def reset_state_variables(self) -> None:
        super().reset_state_variables()
        self._rest(len(self.depleted), self.depleted.shape[1:])

    def prime_feature(self, connection, device, **kwargs) -> None:
        super().prime_feature(connection, device, **kwargs)
        # Also for one that was in a connection before, perhaps on another device.
        self.value.data = self.value.data.to(device)
        self.tc_rec, self.tc_facil = self.tc_rec.to(device), self.tc_facil.to(device)
        self._rest(1, connection.source.shape)

    def _check_values(self) -> None:
        if not ((self.value > 0) & (self.value <= 1)).all():
            raise ValueError(
                f"feature {self.name!r}: U takes numbers above 0 and up to 1"
            )
        for key in ("tc_rec", "tc_facil"):
            if not (getattr(self, key) >= 0).all():
                raise ValueError(
                    f"feature {self.name!r}: {key} takes numbers of 0 or more"
                )

    def _check_shape(self, topology) -> None:
        shape = tuple(topology.source.shape)
        for key, x in (
            ("U", self.value),
            ("tc_rec", self.tc_rec),
            ("tc_facil", self.tc_facil),
        ):
            if x.dim() and tuple(x.shape) != shape:
                raise ValueError(
                    f"feature {self.name!r}: {key} of shape {tuple(x.shape)} is neither "
                    f"one number nor one per source neuron, {shape}"
                )

    # Saved in the state_dict by MulticompartmentConnection (``feature.<name>.<key>``).
    def extra_state_tensors(self) -> dict:
        return {k: getattr(self, k) for k in ("tc_rec", "tc_facil", *self._per_sample)}

    def load_extra_state_tensors(self, tensors: dict) -> None:
        for key, x in tensors.items():
            setattr(self, key, x.detach().clone().to(getattr(self, key)))


class Delay(AbstractFeature):
    # language=rst
    """
    Spikes that take time to arrive, with one delay for all, for each source neuron or for
    each synapse, as the conduction delays of `(Izhikevich 2006)
    <https://doi.org/10.1162/089976606775093882>`_.

    A spike reaches the weights ``value`` ms later than it would without this feature.
    ``Network.run`` itself delivers a spike one step after it was fired, so the whole way
    takes ``value + dt`` ms (``value`` with ``one_step=True`` and the source layer added
    before the target).

    Learning rules act on the arrivals, as in the paper: they find the spikes and the trace
    of the source neuron of a synapse as they were ``value`` ms ago. A target spike just
    after a delayed spike has arrived strengthens the synapse, whenever that spike was
    fired.

    What is under way is kept for each sample. It ends with ``reset_state_variables`` and
    with another number of samples, not with a run. A connection has one at most. It acts
    before the other features, wherever it stands in the pipeline.

    One delay per synapse needs the ``Dense`` shape, and takes more time and memory than one
    per source neuron. ``connection.pre`` then gives every source neuron once for each step
    from 0 to ``max_delay``, ``[batch, steps * source.n]``. The rules of ``MCC_learning``
    work with it, and so does one of your own that hands what it reads to its ``add`` or to
    the ``corr`` of ``connection.topology``. Another feature that reads the spikes gets
    those that were fired, for no one row of arrivals holds for all synapses.

    ``MSTDP`` and ``MSTDPET`` keep a trace of the arrivals, P+. When a delay changes during a
    run, a synapse with a delay of its own goes on with the P+ of its new delay, as if it had
    always had it. With one delay per source neuron, P+ keeps what really arrived.

    Delays per synapse can learn: give ``learning_rule=DelaySTDP``. That goes with every
    rule of the weights but ``MSTDP`` with ``zero_lag=False``, and not with ``Updating``.
    """

    op = "spikes"
    _rewrites = "keeps state"
    _moves = True  # changes when a spike arrives, and not its size
    # The last steps, see _keep(): what :meth:`compute` was given, and
    # ``source.x`` at that time; and ``source.s`` and ``source.x`` in the connection's
    # update(). The two pairs differ by a step, or by none (one_step). ``resized``: what
    # was sent after another feature changed its size, see the connection's _arrive().
    _per_sample = ("sent", "sent_trace", "fired", "fired_trace", "resized")
    _optional = _per_sample  # in a file: only those that its network used
    _early = (
        False  # whether rules read the first pair: ``Updating`` learns in compute()
    )
    _bounded = None  # the value after a learning step, see _steps
    #: Whether every synapse has a delay of its own. Set when it joins a connection.
    per_synapse = False

    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float],
        max_delay: Optional[float] = None,
        learning_rule: Optional[type] = None,
        nu: Optional[Union[list, tuple]] = None,
        reduction: Optional[callable] = None,
    ) -> None:
        # language=rst
        """
        :param name: Name of the feature.
        :param value: Delay in ms, 0 or more: one number, a tensor in the shape of the
            source layer, or one in the shape of the weights, ``[source.n, target.n]``. It
            is rounded to the nearest time step. It may be changed later, but not from one
            per synapse to another form or back; each step then delivers what was fired the
            new delay ago, so a longer delay can deliver a spike twice, and a shorter one
            can leave a spike out.
        :param max_delay: The longest delay in ms that ``value`` may be given later, by
            default the longest in ``value``. So much is kept. When it is changed, what is
            under way is lost; with one delay per synapse, ``MSTDP`` and ``MSTDPET`` then
            start anew. It is saved with the network and loaded with it.
        :param learning_rule: ``bindsnet.learning.MCC_learning.DelaySTDP``, or None for
            delays that stay. It needs one delay per synapse.
        :param nu: The two learning rates of that rule, in ms.
        :param reduction: Method for reducing the changes along the minibatch dimension.
        """
        self.name = name
        value = _read_tensor("value", value, dtype=torch.float32).detach().clone()
        longest = float(value.max()) if value.numel() else 0.0
        self.max_delay = longest if max_delay is None else max_delay
        self._check_values(value)
        self._rest()
        super().__init__(
            name=name,
            value=value,
            range=[0.0, self.max_delay],
            learning_rule=learning_rule,
            nu=nu,
            reduction=reduction,
        )

    @property
    def max_delay(self) -> float:
        # language=rst
        """
        The longest delay in ms that is kept, and the upper bound of delays that learn.
        """
        return self._max_delay

    @max_delay.setter
    def max_delay(self, max_delay: float) -> None:
        self._max_delay, self._bounded, self._held = float(max_delay), None, None
        self.range = [0.0, self._max_delay]

    @property
    def value(self) -> torch.Tensor:
        # language=rst
        """
        The delay in ms: one number, or one per source neuron or per synapse, always in
        ``float32``. It may be set to a number or a tensor.
        """
        return self._value

    @value.setter
    def value(self, value: Union[torch.Tensor, float]) -> None:
        device = self._value.device if "_value" in vars(self) else None
        value = _read_tensor("value", value, dtype=torch.float32, device=device)
        if self.per_synapse and not value.dim():
            value = value.expand(self._value.shape).clone()
        elif self.per_synapse and self._learns and value is not self._value:
            value = value.clone()  # it is changed in place
        self._value = value

    def compute(self, s) -> torch.Tensor:
        # language=rst
        """
        The spikes that arrive in this step, ``[batch, *source.shape]``; with a delay per
        synapse those of every step that is kept, ``[batch, steps * source.n]``.
        """
        self._early = True
        return self.late("sent", s)

    def late(self, key: str, now: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Keep ``now``, the value of this step, under the name ``key``, and return the value
        of a delay ago, in the form of :meth:`compute`.
        """
        steps, length = self._steps()
        if length == 1:
            return now
        self._keep(key, now, length)
        return self._look_back(key, steps, now.shape)

    def _late_resized(self, now: Optional[torch.Tensor], late) -> torch.Tensor:
        # Like late(), for the spikes of this step after other features changed their size.
        # None if there are no such features: then ``late`` it is.
        if now is None:
            self.resized = None
            return late
        if self.resized is None and self.sent is not None:
            # What was sent before such a feature joined arrives in its own size.
            self.resized = self.sent.clone()
            # This step is written again.
            self._at["resized"] = self._at["sent"] + 1
        return self.late("resized", now)

    # A ring, ``[2 * steps, batch, source.n]``, has twice as many rows as steps are kept, and
    # is written backwards. So the last steps are mostly one piece of it, the present one
    # first, and what a neuron reads is at the same place of that piece at every step.

    def _keep(self, key: str, now: torch.Tensor, length: int) -> None:
        if now.requires_grad:
            raise ValueError(
                f"feature {self.name!r}: no gradient passes through a delay; detach the "
                "activity first"
            )
        flat, past = now if now.dim() == 2 else now.flatten(1), getattr(self, key)
        if past is None or past.shape != (2 * length, len(flat), self._n):
            if flat.size(1) != self._n:
                raise ValueError(
                    f"feature {self.name!r}: activity of shape {tuple(now.shape)} from a "
                    f"source layer of {self._n} neurons"
                )
            past = flat.new_zeros(2 * length, len(flat), self._n)
            setattr(self, key, past)
            self._at[key] = 0  # the place in the ring before may lie outside this one
        elif past.dtype != flat.dtype:
            past = past.to(torch.promote_types(past.dtype, flat.dtype))
            setattr(self, key, past)
        if past.is_inference() and not torch.is_inference_mode_enabled():
            past = past.clone()  # one that was made in inference mode is read-only here
            setattr(self, key, past)
        self._at[key] = at = (self._at[key] or len(past)) - 1
        past[at] = flat

    def _last(self, key: str) -> torch.Tensor:
        # The steps that are kept, the present one first: a piece of the ring, or a copy.
        past, at = getattr(self, key), self._at[key]
        length = len(past) // 2
        if at + length <= len(past):
            return past[at : at + length]
        rows = torch.arange(at, at + length, device=past.device) % len(past)
        return past.index_select(0, rows)

    def _look_back(self, key: str, steps, shape) -> torch.Tensor:
        # A copy: the ring goes on, and what was read may be kept.
        past, at = getattr(self, key), self._at[key]
        length, batch = len(past) // 2, past.size(1)
        if isinstance(steps, int):
            return past[(at + steps) % len(past)].reshape(shape).clone()
        last = self._last(key)
        writable = not past.is_inference() or torch.is_inference_mode_enabled()
        if at + length > len(past) and writable:
            # It ends at the front of the ring: put it in one piece.
            past[length:], self._at[key] = last, length
        if self.per_synapse:
            each = last.transpose(0, 1).clone(memory_format=torch.contiguous_format)
            return each.view(batch, -1)
        places = self._held[3]
        if batch not in places:
            places.clear()
            neuron = torch.arange(self._n, device=past.device)
            sample = torch.arange(batch, device=past.device).view(-1, 1)
            places[batch] = (steps.view(-1) * batch + sample) * self._n + neuron
        return last.take(places[batch]).view(shape)

    def update(self, **kwargs) -> None:
        # language=rst
        """
        One step of the learning rule, which keeps the delays within their bounds.
        """
        super().update(**kwargs)
        if self._learns:
            self._bounded = self.value, change_count(self.value)

    def _steps(self) -> tuple:
        # The delay in steps, one number or ``[1, 1, source.n]``, and how many steps are
        # kept. Worked out again when ``value`` or ``dt`` has changed. Delays per synapse
        # go to the shape of the connection, and None stands in their place.
        dt, held = self.connection.dt, self._held
        if dt is None:
            raise RuntimeError(
                f"feature {self.name!r} needs the time step: add the connection to a "
                "Network, or set connection.dt"
            )
        if held is None or held[0] != dt or not unchanged(self.value, *held[1]):
            value = self.value.detach()
            if self._bounded is not None and unchanged(self.value, *self._bounded):
                value = value.double()  # from its rule, so it needs no check
            else:
                value = value.double().cpu()
                self._check_values(value)
                self._check_shape(self.connection.topology)
            # Rounded in the same way, or the longest delay could be longer than what is
            # kept: 0.15 ms are 1.4999999999999998 steps of 0.1, and 1.50000006 as float32.
            longest = torch.tensor(self.max_delay, dtype=torch.float32).double()
            length = int((longest / float(dt)).round()) + 1
            steps = (value / float(dt)).round().long().flatten().clamp(max=length - 1)
            if self.per_synapse:
                steps = steps.view(value.shape).to(self.value.device)
                shape = self.connection.topology
                before, steps = shape.length, shape.set_delays(steps, length)
                shape.changing = self._learns and self.connection._learning
                self.connection._new_source_size(before * self._n, length * self._n)
            elif (steps == steps[0]).all():
                steps = int(steps[0])
            else:
                steps = steps.view(1, 1, -1).to(self.value.device)
            # At last the places that the neurons read, see _look_back().
            held = dt, (self.value, change_count(self.value)), (steps, length), {}
            self._held = held
        return held[2]

    ### What learning rules read, see MulticompartmentConnection.pre ###

    def remember(self, source) -> None:
        # language=rst
        """
        Keep the spikes and the trace of ``source`` for the learning rules. The connection
        calls it once per step, before they run.
        """
        self._early = False
        length = self._steps()[1]
        if length == 1 or not self._is_read():
            return
        self._keep("fired", source.s, length)
        if source.traces:
            self._keep("fired_trace", source.x, length)

    def arrived(self, var: str, source) -> torch.Tensor:
        # language=rst
        """
        Variable ``var`` of the source layer, ``"s"`` or ``"x"``, as it was a delay ago.
        """
        now = getattr(source, var)
        steps, length = self._steps()
        if length == 1:
            return now
        pair = self._per_sample[:2] if self._early else self._per_sample[2:]
        key = dict(zip("sx", pair)).get(var)
        if key is None:
            raise NotImplementedError(
                f"feature {self.name!r} keeps the spikes and the trace of the source "
                f"layer, not {var!r}, so a learning rule cannot read that behind a delay"
            )
        past = getattr(self, key)
        if past is None or len(past) != 2 * length:
            if self._is_read():  # after a reset, or a change of the time that is kept
                if self.per_synapse:
                    return now.new_zeros(len(now), length * self._n)
                return torch.zeros_like(now)
            raise RuntimeError(
                f"feature {self.name!r} keeps nothing for a learning rule, because no "
                "feature of its connection has one"
            )
        return self._look_back(key, steps, now.shape)

    def _is_read(self) -> bool:
        return any(getattr(f, "_learns", False) for f in self.connection.pipeline)

    def is_read_early(self) -> bool:
        # language=rst
        """
        Whether a rule learns while the connection computes its output (``Updating``).
        """
        return any(getattr(f, "drives_update", False) for f in self.connection.pipeline)

    def _is_kept(self, key: str) -> bool:
        # Whether this connection uses that one of ``_per_sample``.
        if key == "sent_trace":
            return self.connection.keep_delivered_trace or self.is_read_early()
        if key == "resized":
            others = (f for f in self.connection.pipeline if f is not self)
            resizes = any(getattr(f, "op", None) == "spikes" for f in others)
            return self.per_synapse and resizes
        return key == "sent" or self._is_read()

    def _rest(self) -> None:
        self.__dict__.update(dict.fromkeys(self._per_sample))
        self._at = dict.fromkeys(self._per_sample, 0)  # where the last step is

    def reset_state_variables(self) -> None:
        super().reset_state_variables()
        self._rest()

    def prime_feature(self, connection, device, **kwargs) -> None:
        # One target neuron makes the two forms alike for a source of ``[n, 1]``.
        shape, topology = tuple(self.value.shape), connection.topology
        self.per_synapse = shape == topology.param_shape and shape != tuple(
            connection.source.shape
        )
        self._check_rule()
        super().prime_feature(connection, device, **kwargs)
        # Also for one that was in a connection before, perhaps on another device.
        self.value.data = self.value.data.to(device)
        self._n, self._held = connection.source.n, None
        self._rest()

    def _check_rule(self) -> None:
        from ..learning.MCC_learning import DelaySTDP

        rule = self.learning_rule
        if rule is None or not isinstance(rule, type):  # none, or built already
            return
        if not issubclass(rule, DelaySTDP):
            raise ValueError(
                f"feature {self.name!r}: delays learn by DelaySTDP, not {rule.__name__}"
            )
        if not self.per_synapse:
            raise ValueError(
                f"feature {self.name!r}: only delays per synapse can learn, a value in "
                "the shape of the weights"
            )

    def check_pipeline(self, pipeline) -> None:
        # language=rst
        """
        Refuse what cannot work with a delay per synapse. The connection calls it.
        """
        topology = self.connection.topology
        why = None
        if type(getattr(topology, "plain", topology)) is not Dense:
            # Not one derived from it either: its methods would not be called.
            why = f"needs the Dense shape itself, not {type(topology).__name__}"
        elif topology._large:
            why = "takes too much memory between this many neurons"
        for f in pipeline:
            if getattr(f, "op", None) == "mean":
                why = f"does not go with {f.name!r}, which takes the mean of the spikes"
            elif isinstance(f, _Adaptation):
                why = f"does not go with {f.name!r}, which reads one row of spikes"
            elif self._learns and isinstance(f, Updating):
                why = f"that learns does not go with {f.name!r}: it is updated last"
            elif self._learns and self._reads_late(f):
                why = (
                    f"that learns does not go with the MSTDP of {f.name!r}, which reads "
                    "the step before with the delays of this one: take MSTDPET or "
                    "zero_lag=True"
                )
        if why:
            raise ValueError(f"feature {self.name!r}: one delay per synapse {why}")

    @staticmethod
    def _reads_late(f) -> bool:
        from ..learning.MCC_learning import MSTDP

        rule = getattr(f, "learning_rule", None)
        return isinstance(rule, MSTDP) and not rule.zero_lag

    def _check_values(self, value: torch.Tensor) -> None:
        if not (0 <= self.max_delay < float("inf")):
            raise ValueError(
                f"feature {self.name!r}: max_delay takes a time of 0 or more in ms, not "
                f"{self.max_delay}"
            )
        # With room for the rounding of ``float32``.
        if not ((value >= 0) & (value <= self.max_delay * (1 + 1e-6))).all():
            raise ValueError(
                f"feature {self.name!r}: delays go from 0 to max_delay = "
                f"{self.max_delay:g} ms"
            )

    def _check_shape(self, topology) -> None:
        shape, own = tuple(topology.source.shape), tuple(self.value.shape)
        if self.per_synapse and own != topology.param_shape:
            raise ValueError(
                f"feature {self.name!r} was built with a delay per synapse, "
                f"{topology.param_shape}, and now has delays of shape {own}: make a new one"
            )
        if own and not self.per_synapse and own != shape:
            raise ValueError(
                f"feature {self.name!r}: delays of shape {own} are neither one number nor "
                f"one per source neuron, {shape}, nor given as one per synapse, "
                f"{topology.param_shape}, when the connection was made"
            )

    # Saved in the state_dict by MulticompartmentConnection (``feature.<name>.<key>``), and
    # in a pickle: copies of what is under way, ``[batch, steps, source.n]``, the oldest
    # step first. A network with another rule, or none, takes what it uses of a state_dict;
    # what it does not find starts empty.
    def _under_way(self) -> dict:
        kept = (key for key in self._per_sample if getattr(self, key) is not None)
        return {key: self._last(key).flip(0).transpose(0, 1) for key in kept}

    def _to_ring(self, key: str, past: torch.Tensor) -> None:
        last = past.detach().flip(1).transpose(0, 1)
        setattr(self, key, torch.cat((last, torch.zeros_like(last))))
        self._at[key] = 0

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        for key, past in self._under_way().items():
            state[key] = past.contiguous()
        # Where the present step is.
        state["_at"] = {
            k: 0 if state[k] is None else state[k].size(1) - 1 for k in self._at
        }
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        for key in self._per_sample:
            past = getattr(self, key)
            if past is not None:
                self._to_ring(key, past.roll(past.size(1) - 1 - self._at[key], 1))

    def extra_state_tensors(self) -> dict:
        under_way = {k: past.contiguous() for k, past in self._under_way().items()}
        longest = torch.tensor(self.max_delay, dtype=torch.float64)
        return {"max_delay": longest, **under_way}

    def load_extra_state_tensors(self, tensors: dict) -> None:
        self._rest()
        self._held = None
        if "max_delay" in tensors:
            self.max_delay = float(tensors["max_delay"])
        self._check_values(self.value)
        length = None if self.connection.dt is None else self._steps()[1]
        for key in self._per_sample:
            past = tensors.get(key)
            if past is None or not self._is_kept(key):
                continue
            if past.size(2) != self._n or length not in (None, past.size(1)):
                raise ValueError(
                    f"{key} holds {past.size(1)} steps of {past.size(2)} neurons, and "
                    f"here {length} steps of {self._n} are kept: the time step differs, "
                    "or the source layer"
                )
            self._to_ring(key, past.to(self.value.device))


class Weight(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        range: Optional[Sequence[float]] = None,
        norm: Optional[Union[torch.Tensor, float, int]] = None,
        norm_frequency: Optional[str] = "sample",
        learning_rule: Optional[bindsnet.learning.LearningRule] = None,
        nu: Optional[Union[list, tuple]] = None,
        reduction: Optional[callable] = None,
        enforce_polarity: Optional[bool] = False,
        decay: float = 0.0,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Multiplies signals by scalars

        :param name: Name of the feature
        :param value: Values to scale signals by
        :param value_dtype: Data type for :code:`value` tensor
        :param range: Range of acceptable values for the :code:`value` parameter
        :param norm: Value which all values in :code:`value` will sum to. Normalization of values occurs after each sample
            and after the value has been updated by the learning rule (if there is one)
        :param norm_frequency: How often to normalize weights:

            * 'sample': weights normalized after each sample
            * 'time step': weights normalized after each time step

        :param learning_rule: Rule which will modify the :code:`value` after each sample
        :param nu: Learning rate for the learning rule: a number, or a pair for pre- and
            post-synaptic events, of which each may be a tensor with one rate per weight
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension
        :param enforce_polarity: Keeps every source neuron excitatory or inhibitory
            (Dale's principle). The sign is that of the sum of the neuron's starting
            weights; a sum of 0 counts as excitatory. Starting weights of the other sign
            become 0, and no weight crosses 0 while learning. On a convolution the sign
            is per input channel. A bool tensor in the form of the weights gives the
            signs by hand: :code:`True` for 0 or more, :code:`False` for 0 or less.
        :param decay: Fraction of :code:`value` lost at each learning step, with or without a learning rule
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        :param mask: Bool tensor in the form of the weights: where it is :code:`True`, the
            weight is held at 0, whatever ``range`` is, and gets no gradient.

        Any further keyword arguments (e.g. ``x_tar``, ``mu``, ``tc_plus``) are
        forwarded to the learning rule when it is instantiated.
        """

        if norm_frequency not in ("sample", "time step"):
            raise ValueError(
                "norm_frequency takes 'sample' or 'time step', not "
                f"{norm_frequency!r:.60}"
            )
        self.norm_frequency = norm_frequency
        self.enforce_polarity = enforce_polarity
        if norm_frequency == "time step":
            self.is_static = False  # normalization changes ``value`` at every step
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
                raise TypeError(f"feature {name!r}: mask takes a bool tensor")
            self.mask = mask.clone()
        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            range=[-torch.inf, +torch.inf] if range is None else range,
            norm=norm,
            learning_rule=learning_rule,
            nu=nu,
            reduction=reduction,
            decay=decay,
            sparse=sparse,
            batch_size=batch_size,
            **kwargs,
        )
        if mask is None:
            return
        if sparse:
            raise ValueError(
                f"feature {name!r}: a sparse value has no mask; what it does not store "
                "is 0 and stays 0"
            )
        if isinstance(self.value, (float, int)):
            self.value = torch.full(mask.shape, self.value, dtype=value_dtype)
        if self.value is not None:
            self.mask = self.mask.to(self.value.device)
            self.value = self._masked(self.value)

    is_static = True
    value_only = True

    # True where a weight is held at 0; None if none is.
    mask = None

    @property
    def _range_free(self) -> Optional[torch.Tensor]:
        return self.mask

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        if not self._mask_holds():
            self.apply_mask()
        if self.mask is not None and self._gets_gradient():
            # A missing synapse gets none, so an optimizer leaves it at 0.
            return self.value.masked_fill(self.mask, 0)
        return self.value

    def _gets_gradient(self) -> bool:
        # Whether autograd is at work and collects a gradient in the weights themselves.
        value = self.value
        return value.requires_grad and value.is_leaf and torch.is_grad_enabled()

    def _mask_holds(self) -> bool:
        # A learning step ends with the masked weights at 0. Any other write into the
        # weights, such as ``conn.w.fill_(1)``, may have changed them.
        return self.mask is None or bool(
            self._held and unchanged(self.value, *self._held)
        )

    def initialize_value(self) -> torch.Tensor:
        draw = self._draw()
        return draw if self.mask is None else self._masked(draw)

    def _masked(self, value: torch.Tensor) -> torch.Tensor:
        form = tuple(self.mask.shape)
        if tuple(value.shape[-len(form) :]) != form:
            raise ValueError(
                f"feature {self.name!r} has a mask of shape {form} for weights of shape "
                f"{tuple(value.shape)}"
            )
        return value.masked_fill(self.mask, 0)

    def prime_feature(self, connection, device, **kwargs) -> None:
        if self.mask is not None and not self.is_primed:
            form, want = tuple(self.mask.shape), connection.topology.param_shape
            if want is not None and form != tuple(want):
                raise ValueError(
                    f"feature {self.name!r} has a mask of shape {form}; this connection "
                    f"needs {tuple(want)}"
                )
        super().prime_feature(connection, device, **kwargs)
        if self.mask is not None:
            self.mask = self.mask.to(device)

    def _make_bounds(self) -> tuple:
        # The one clamp that ends a learning step also holds the masked weights at 0.
        low, high = super()._make_bounds()
        if self.mask is None:
            return low, high
        value = self.value
        return tuple(
            torch.as_tensor(end if r is None else r, dtype=value.dtype)
            .to(value.device)
            .masked_fill(self.mask, 0)
            for r, end in ((low, -np.inf), (high, np.inf))
        )

    def apply_mask(self) -> None:
        # language=rst
        """
        Set the weights that ``mask`` holds at 0 to 0 again, after a write to ``value``.
        """
        if self.mask is not None:
            value = self.value
            if change_count(value) is None:  # made in inference mode: writes only there
                with torch.inference_mode():
                    self.mask_(self.mask)
            elif value.requires_grad and value.is_leaf:
                # Autograd refuses a write into weights that get a gradient. It need not
                # see this one, which as a rule puts 0 where 0 was: a backward pass
                # through earlier steps stays right.
                value.data.masked_fill_(self.mask, 0)
            else:
                self.mask_(self.mask)
            self._held = value, change_count(value)

    def load_mask(self, mask: Optional[torch.Tensor]) -> None:
        # language=rst
        """
        Take the mask of a ``state_dict`` in place of the present one, and apply it to the
        weights. None, for a file without one, keeps the present mask.
        """
        if mask is not None:
            if self.stored is not None:
                raise ValueError("a sparse weight takes no mask")
            form = tuple(self.value.shape)
            if tuple(mask.shape) != form[len(form) - mask.dim() :]:
                raise ValueError(
                    f"the mask in the file has shape {tuple(mask.shape)}, the weights "
                    f"have {form}"
                )
            if self.mask is not None and (self.mask & ~mask.to(self.mask.device)).any():
                warnings.warn(
                    f"feature {self.name!r}: the mask in the file lets weights act that "
                    "this connection held at 0. The file's mask is used."
                )
            self.mask, self._bounds = mask.clone().to(self.value.device), None
        self.apply_mask()

    @property
    def defer(self) -> Optional[callable]:
        # language=rst
        """
        What the connection runs once a step's output is computed: normalization at
        every time step. The output uses the weights from before it, without a copy.
        """
        return self._normalize_step if self.norm_frequency == "time step" else None

    def _normalize_step(self) -> None:
        self.normalize(time_step_norm=True)

    def normalize(self, time_step_norm=False) -> None:
        # 'time_step_norm' will indicate if normalize is being called from compute()
        # or from network.py (after a sample is completed)

        if self.norm_frequency == "time step" and time_step_norm:
            super().normalize()

        if self.norm_frequency == "sample" and not time_step_norm:
            super().normalize()


class Bias(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        range: Optional[Sequence[float]] = None,
        norm: Optional[Union[torch.Tensor, float, int]] = None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Adds scalars to signals

        :param name: Name of the feature
        :param value: Values to add to the signals, whether or not a synapse carried a
            spike: one per synapse (``[source, target]``), which a target sums over its
            synapses, or one per target neuron (``[target]``; per output channel of a
            convolution).
        :param value_dtype: Data type for :code:`value` tensor
        :param range: Range of acceptable values for the :code:`value` parameter
        :param norm: Value which all values in :code:`value` will sum to. Normalization of values occurs after each sample
            and after the value has been updated by the learning rule (if there is one)
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            range=[-torch.inf, +torch.inf] if range is None else range,
            norm=norm,
            sparse=sparse,
            batch_size=batch_size,
        )

    # Bias is additive: folds as ``B <- B + value`` in the connection's pipeline.
    op = "add"
    is_static = True
    value_only = True

    # Whether ``value`` holds one number per target neuron.
    per_target = False

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Additive offset added to every synapse (independent of the spikes).
        return self.value

    def initialize_value(self) -> torch.Tensor:
        return self._draw()

    def _check_shape(self, topology) -> None:
        shape = tuple(self.value.shape)
        self.per_target = shape == topology.bias_shape != topology.param_shape
        if not self.per_target:
            super()._check_shape(topology)
        elif self.norm is not None:
            raise ValueError(
                f"feature {self.name!r}: norm needs one value per synapse, not per target"
            )


class Intensity(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        range: Optional[Sequence[float]] = None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Multiply all signals by a scalar

        :param name: Name of the feature
        :param value: Values to scale signals by
        :param value_dtype: Data type for :code:`value` tensor
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """
        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            range=range,
            sparse=sparse,
            batch_size=batch_size,
        )

    is_static = True
    value_only = True

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        return self.value

    def initialize_value(self) -> torch.Tensor:
        signs = torch.sign(torch.randint(-1, +2, self._full_form()))
        return torch.clamp(signs, self.range[0], self.range[1]).to(self.value_dtype)


class Degradation(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        degrade_function: callable = None,
        *,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Degrades propagating spikes according to :code:`degrade_function`.

        :param name: Name of the feature
        :param value: Value used to degrade feature
        :param value_dtype: Data type for :code:`value` tensor
        :param degrade_function: Callable function which takes a single argument (:code:`value`) and returns a tensor or
            constant to be *subtracted* from the propagating spikes.
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            sparse=sparse,
            batch_size=batch_size,
        )

        self.degrade_function = degrade_function

    # Degradation is subtractive: folded as ``B <- B - degrade_function(value)``.
    op = "sub"
    is_static = True

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Subtractive offset (via degrade_function) applied to every synapse.
        if self.degrade_function is not None:
            return self.degrade_function(self.value)
        return self.value


class _AdaptationANN(nn.Module):
    # The small network that decides for each synapse, from its last spikes, whether it
    # opens or closes.
    def __init__(self, first: torch.Tensor, second: torch.Tensor) -> None:
        super().__init__()
        self.fc1 = nn.Linear(first.shape[0], first.shape[1], bias=False)
        self.fc2 = nn.Linear(first.shape[1], 1, bias=False)
        with torch.no_grad():
            self.fc1.weight.data = first
            self.fc2.weight.data = second
        self.to(first.device)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))  # MUST HAVE output between -1 and 1


class _Adaptation(AbstractFeature):
    # What the two adaptation features share.

    dense_only = True
    # Value evolves with the spike history every step; never cacheable.
    is_static = False
    _rewrites = "adapts"

    def __init__(
        self,
        name: str,
        value: torch.Tensor,
        value_dtype: torch.dtype,
        ann_values: Union[list, tuple],
        const_update_rate: float,
        const_decay: float,
        sparse: bool,
        batch_size: int,
    ) -> None:
        if value is None or ann_values is None:
            raise ValueError(
                f"feature {name!r} needs value, the starting mask, and ann_values, the "
                "two weight matrices of its small network"
            )
        value = value.to(value_dtype)
        self.init_value = value.clone().detach()  # initial mask
        self.mask = value  # final decision of the ANN
        self.ann = _AdaptationANN(*ann_values)
        self.spike_buffer = torch.zeros(
            (value.numel(), ann_values[0].shape[1]),
            device=ann_values[0].device,
            dtype=torch.bool,
        )
        self.counter = 0
        self.start_counter = False
        self.const_update_rate = const_update_rate
        self.const_decay = const_decay

        super().__init__(
            name=name,
            value=torch.zeros_like(value),
            value_dtype=value_dtype,
            sparse=sparse,
            batch_size=batch_size,
        )

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # This feature needs the per-synapse spikes, so build them from s. The
        # mask is connectivity, shared by the batch: a synapse is active when its
        # pre-synaptic neuron spiked in any sample.
        conn_spikes = (
            s.view(s.size(0), -1, 1)
            .expand(s.size(0), s.size(1), self.value.size(-1))
            .any(0)
        )

        # Update the spike buffer
        if self.start_counter == False or conn_spikes.sum() > 0:
            self.start_counter = True
            self.spike_buffer[:, self.counter % self.spike_buffer.shape[1]] = (
                conn_spikes.flatten()
            )
            self.counter += 1

        # Update the masks
        if self.counter % self.spike_buffer.shape[1] == 0:
            with torch.no_grad():
                ann_decision = self.ann(self.spike_buffer.to(self.value_dtype))
            self.mask += (
                ann_decision.view(self.mask.shape) * self.const_update_rate
            )  # update mask with learning rate fraction
            self.mask += self.const_decay  # spontaneous activate synapses
            self.mask = torch.clamp(self.mask, -1, 1)  # cap the mask

            self.value = (self.mask > 0).to(self.value_dtype)
            if self.sparse:
                self.value = self.value.to_sparse()

        return self.value

    def reset_state_variables(
        self,
    ):
        super().reset_state_variables()
        self.spike_buffer = torch.zeros_like(self.spike_buffer)
        self.counter = 0
        self.start_counter = False
        self.value = self.init_value.clone().detach()  # initial mask

    # The state besides ``value``, saved in the state_dict by MulticompartmentConnection
    # (``feature.<name>.<key>``).
    def extra_state_tensors(self) -> dict:
        return {
            "mask": self.mask,
            "spike_buffer": self.spike_buffer,
            "counter": torch.tensor(self.counter),
            "start_counter": torch.tensor(self.start_counter),
        }

    def load_extra_state_tensors(self, tensors: dict) -> None:
        for name in ("mask", "spike_buffer"):
            if name in tensors:
                setattr(
                    self, name, tensors[name].clone().to(getattr(self, name).device)
                )
        if "counter" in tensors:
            self.counter = int(tensors["counter"])
        if "start_counter" in tensors:
            self.start_counter = bool(tensors["start_counter"])


class AdaptationBaseSynapsHistory(_Adaptation):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        ann_values: Union[list, tuple] = None,
        const_update_rate: float = 0.1,
        const_decay: float = 0.001,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        The ANN will be use on each synaps to messure the previous activity of the neuron and descide to close or open connection.

        :param name: Name of the feature
        :param value: Values to be use to build an initial mask for the synapses.
        :param value_dtype: Data type for :code:`value` tensor
        :param ann_values: Values to be use to build an ANN that will adapt the connectivity of the layer.
        :param const_update_rate: The mask upatate rate of the ANN decision.
        :param const_decay: The spontaneous activation of the synapses.
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """
        super().__init__(
            name,
            value,
            value_dtype,
            ann_values,
            const_update_rate,
            const_decay,
            sparse,
            batch_size,
        )


class AdaptationBaseOtherSynaps(_Adaptation):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        ann_values: Union[list, tuple] = None,
        const_update_rate: float = 0.1,
        const_decay: float = 0.01,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        The ANN will be use on each synaps to messure the previous activity of the neuron and descide to close or open connection.

        :param name: Name of the feature
        :param value: Values to be use to build an initial mask for the synapses.
        :param value_dtype: Data type for :code:`value` tensor
        :param ann_values: Values to be use to build an ANN that will adapt the connectivity of the layer.
        :param const_update_rate: The mask upatate rate of the ANN decision.
        :param const_decay: The spontaneous activation of the synapses.
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """
        super().__init__(
            name,
            value,
            value_dtype,
            ann_values,
            const_update_rate,
            const_decay,
            sparse,
            batch_size,
        )


### Sub Features ###


class AbstractSubFeature(ABC):
    # language=rst
    """
    A way to inject a features methods (like normalization, learning, etc.) into the pipeline for user controlled
    execution.
    """

    # Runs a side effect on every step; the pipeline must never be cached
    # around it.
    is_static = False

    # Whether it runs the learning rule of its parent.
    drives_update = False

    @abstractmethod
    def __init__(
        self,
        name: str,
        parent_feature: AbstractFeature,
    ) -> None:
        # language=rst
        """
        Instantiates a :code:`Augment` object. Will assign all incoming arguments as class variables.

        :param name: Name of the augment
        :param parent_feature: Primary feature which the augment will modify
        """

        self.name = name
        self.parent = parent_feature
        self.sub_feature = None  # <-- Defined in non-abstract constructor

    def compute(self, s):
        # language=rst
        """
        Proxy to run a parent feature's side-effect (e.g. normalize/update) from
        inside the pipeline. Returns ``None`` so the fold skips it entirely.
        """

        # sub_feature should be defined in the non-abstract constructor
        self.sub_feature()
        return None

    # The connection calls these on every pipeline entry. A sub-feature has no
    # value of its own: its work runs in compute(), and its parent feature is
    # primed, updated, normalized and reset as a pipeline entry itself.
    def prime_feature(self, connection, device, **kwargs) -> None:
        topology = connection.topology
        if topology.param_shape is None or (self.drives_update and not topology.learns):
            raise ValueError(
                f"sub-feature {self.name!r} ({type(self).__name__}) cannot be used on a "
                f"{type(topology).__name__} connection: there is nothing to run it on"
            )
        rule = getattr(self.parent, "learning_rule", None)
        rule = rule if isinstance(rule, type) else type(rule)
        if self.drives_update and getattr(rule, "_takes_reward", False):
            raise ValueError(
                f"sub-feature {self.name!r} ({type(self).__name__}) cannot run "
                f"{rule.__name__}: this rule learns from a reward, which reaches only the "
                "connection's own update"
            )

    def update(self, **kwargs) -> None:
        pass

    def normalize(self) -> None:
        pass

    def reset_state_variables(self) -> None:
        pass


class Normalization(AbstractSubFeature):
    # language=rst
    """
    Normalize parent features values so each target neuron has sum of feature values equal to a desired value :code:`norm`.
    """

    def __init__(
        self,
        name: str,
        parent_feature: AbstractFeature,
    ) -> None:
        super().__init__(name, parent_feature)

        self.sub_feature = self.parent.normalize


class Updating(AbstractSubFeature):
    # language=rst
    """
    Update parent features values using the assigned update rule, at this entry's
    place in the pipeline. The connection's own update then skips the parent, so it
    learns once per step. It does not learn while the learning of the network is switched
    off (``Network.train(False)``). A rule that learns from a reward cannot be used.
    """

    drives_update = True

    def __init__(
        self,
        name: str,
        parent_feature: AbstractFeature,
    ) -> None:
        super().__init__(name, parent_feature)

        self.sub_feature = self.parent.update

    @property
    def _rewrites(self) -> Optional[str]:
        # As for a feature: twice in a pipeline, it would update the parent twice.
        changes = getattr(self.parent, "_rewrites", None) is not None
        return f"updates {self.parent.name!r}" if changes else None

    def compute(self, s) -> None:
        connection = self.parent.connection
        if connection is None or connection._learning:
            self.sub_feature()
