import warnings
from abc import ABC, abstractmethod
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import device
from torch.nn import Parameter

import bindsnet.learning


class AbstractFeature(ABC):
    # language=rst
    """
    Features to operate on signals traversing a connection.
    """

    # How this feature folds in the connection's affine pipeline (see
    # :meth:`MulticompartmentConnection.compute`): ``"mul"`` (elementwise multiply,
    # the default), ``"add"`` or ``"sub"`` (elementwise add/subtract of the value
    # returned by :meth:`compute`).
    op = "mul"

    # Whether :meth:`compute` returns the same value every step until the
    # feature is mutated through the connection (learning update, normalize,
    # reset, device move). Static-only pipelines let the connection cache the
    # folded factors between mutations. Features whose value depends on the
    # incoming spikes or is resampled per step must set this to ``False``.
    is_static = True

    # Whether a sparse ``[source.n, target.n]`` value is stored ``batch_size`` times.
    # One shared copy is enough, unless :meth:`compute` draws anew for each sample.
    copy_per_sample = False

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
        :param nu: Learning rate for the learning rule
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

        ## Backend ##
        self.is_primed = False

        from ..learning.MCC_learning import (
            MSTDP,
            MSTDPET,
            DiehlAndCook,
            Hebbian,
            NoOp,
            PostPre,
        )

        supported_rules = [
            NoOp,
            PostPre,
            Hebbian,
            DiehlAndCook,
            MSTDP,
            MSTDPET,
        ]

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
        assert learning_rule is None or (
            learning_rule in supported_rules
        ), "Feature {0}'s learning_rule should be of type bindsnet.LearningRule not {1}".format(
            name, type(learning_rule)
        )
        assert nu is None or isinstance(
            nu, (list, tuple)
        ), "Feature {0}'s nu should be of type list or tuple, not {1}".format(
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

        self.assert_valid_range()
        if value is None:
            return

        self.assert_feature_in_range()
        self.value = self.cast_dtype_if_needed(self.value, value_dtype)
        if not self.sparse:
            return

        if len(self.value.shape) == 2:
            copies = self.batch_size if self.copy_per_sample else 1
            self.value = self.value.unsqueeze(0).repeat(copies, 1, 1)

        self.value = self.value.to_sparse()
        assert not getattr(
            self, "enforce_polarity", False
        ), "enforce_polarity isn't supported for sparse tensors"

    @staticmethod
    def cast_dtype_if_needed(value, value_dtype):
        if value.dtype != value_dtype:
            warnings.warn(
                f"Provided value has data type {value.dtype} but parameter w_dtype is {value_dtype}"
            )
            return value.to(dtype=value_dtype)
        else:
            return value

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
        default), or an additive/subtractive offset (``"add"``/``"sub"``).
        """
        pass

    def prime_feature(self, connection, device, **kwargs) -> None:
        # language=rst
        """
        Prepares a feature after it has been placed in a connection. This takes care of learning rules, feature
        value initialization, and asserting that features have proper shape. Should occur after primary constructor.
        """

        # Note: DO NOT move NoOp to global; cyclical dependency
        from ..learning.MCC_learning import NoOp

        # Check if feature is already primed
        if self.is_primed:
            return
        self.is_primed = True

        # Check if feature is a child feature
        if self.parent_feature is not None:
            self.link(self.parent_feature)
            return

        # Check if values/norms are the correct shape
        if isinstance(self.value, torch.Tensor):
            if self.sparse:
                assert tuple(self.value.shape[1:]) == (
                    connection.source.n,
                    connection.target.n,
                )
            else:
                assert tuple(self.value.shape) == (
                    connection.source.n,
                    connection.target.n,
                )

        if self.norm is not None and isinstance(self.norm, torch.Tensor):
            assert self.norm.shape[0] == connection.target.n

        #### Initialize feature value ####
        if self.value is None:
            self.value = (
                self.initialize_value()
            )  # This should be defined per the sub-class

        if isinstance(self.value, (int, float)):
            self.value = torch.Tensor([self.value])

        # Parameterize and send to proper device
        # Note: Floating is used here to avoid dtype conflicts
        self.value = Parameter(self.value, requires_grad=False).to(device)

        ##### Initialize learning rule #####

        # Default is NoOp
        if self.learning_rule is None:
            self.learning_rule = NoOp

        # Rule-specific options given to the feature (e.g. ``x_tar``, ``mu``,
        # ``tc_plus``) are forwarded to the rule; connection-level kwargs win.
        self.learning_rule = self.learning_rule(
            connection=connection,
            feature_value=self.value,
            range=self.range,
            nu=self.nu,
            reduction=self.reduction,
            decay=self.decay,
            **{**self.kwargs, **kwargs},
        )

        #### Recycle unnecessary variables ####
        del self.nu, self.reduction, self.decay, self.range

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
        equal to ``self.norm``.
        """

        if self.norm is not None:
            if self.sparse:
                abs_sum = self.value.abs().sum(1).to_dense()
                abs_sum[abs_sum == 0] = 1.0
                abs_sum = abs_sum.unsqueeze(1).expand(-1, *self.value.shape[1:])
                # In place: the learning rule holds this same tensor.
                self.value.copy_(self.value * (self.norm / abs_sum))
            else:
                abs_sum = self.value.abs().sum(0).unsqueeze(0)
                abs_sum[abs_sum == 0] = 1.0
                self.value *= self.norm / abs_sum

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
        assert (
            parent_feature.is_primed
        ), f"Prime parent feature before linking: {parent_feature}"

        # Note: DO NOT move NoOp to global; cyclical dependency
        from ..learning.MCC_learning import NoOp

        # Link values, disable learning for this feature
        self.value = parent_feature.value
        self.learning_rule = NoOp()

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
            assert (
                r[0] < r[1]
            ).all(), f"Invalid range for feature {self.name}: a min is larger than an adjacent max"
        else:
            assert (
                r[0] < r[1]
            ), f"Invalid range for feature {self.name}: the min value is larger than the max value"

    def assert_feature_in_range(self):
        r = self.range
        f = self.value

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

    def assert_valid_shape(self, source_shape, target_shape, f):
        # Multidimensional feat
        if (not self.sparse and len(f.shape) > 1) or (
            self.sparse and len(f.shape[1:]) > 1
        ):
            if self.sparse:
                f_shape = f.shape[1:]
                expected = ("batch_size", source_shape, target_shape)
            else:
                f_shape = f.shape
                expected = (source_shape, target_shape)
            assert f_shape == (
                source_shape,
                target_shape,
            ), f"Feature {self.name} has an incorrect shape of {f.shape}. Should be of shape {expected}"
        # Else assume scalar, which is a valid shape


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
        :param nu: Learning rate for the learning rule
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
        values = torch.bernoulli(self.value.values())
        mask = values != 0
        indices = self.value.indices()[:, mask]
        non_zero = values[mask]
        return torch.sparse_coo_tensor(indices, non_zero, self.value.size())

    # Resampled every step; never cacheable.
    is_static = False

    # Each sample of a sparse value has its own draw.
    copy_per_sample = True

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Factor: a fresh Bernoulli draw each step (resampled, never cached).
        if self.sparse:
            return self.sparse_bernoulli()
        return torch.bernoulli(self.value)

    def prime_feature(self, connection, device, **kwargs) -> None:
        ## Initialize value ###
        if self.value is None:
            self.initialize_value = lambda: torch.clamp(
                torch.rand(connection.source.n, connection.target.n, device=device),
                self.range[0],
                self.range[1],
            )

        super().prime_feature(connection, device, **kwargs)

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
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        ### Assertions ###
        if isinstance(value, torch.Tensor):
            assert (
                value.dtype == torch.bool
            ), "Mask must be of type bool, not {}".format(value.dtype)
        elif value is not None:
            assert isinstance(value, bool), "Mask must be of type bool, not {}".format(
                value.dtype
            )

            # Send boolean to tensor (priming wont work if it's not a tensor)
            value = torch.tensor(value)

        super().__init__(
            name=name,
            value=value,
            value_dtype=torch.bool,
            sparse=sparse,
            batch_size=batch_size,
        )
        self.name = name
        self.value = value

    def compute(self, s) -> torch.Tensor:
        return self.value

    def prime_feature(self, connection, device, **kwargs) -> None:
        # Check if feature is already primed
        if self.is_primed:
            return
        self.is_primed = True

        #### Initialize feature value ####
        if self.value is None:
            self.value = (
                torch.rand(connection.source.n, connection.target.n) > 0.99
            ).to(device=device)
        self.value = Parameter(self.value, requires_grad=False).to(device)

        #### Assertions ####
        # Check if tensor values are the correct shape
        if isinstance(self.value, torch.Tensor):
            self.assert_valid_shape(
                connection.source.n, connection.target.n, self.value
            )

        ##### Initialize learning rule #####
        # Note: DO NOT move NoOp to global; cyclical dependency
        from ..learning.MCC_learning import NoOp

        # Default is NoOp
        if self.learning_rule is None:
            self.learning_rule = NoOp

        self.learning_rule = self.learning_rule(
            connection=connection,
            feature=self.value,
            range=self.range,
            nu=self.nu,
            reduction=self.reduction,
            decay=self.decay,
            **kwargs,
        )


class MeanField(AbstractFeature):
    # Depends on the incoming spikes; never cacheable.
    is_static = False

    def __init__(self, name: str = "mean_field") -> None:
        # language=rst
        """
        Takes the mean of each sample's incoming spikes, and outputs that mean across
        every synapse in the connection.

        :param name: Name of the feature.
        """
        super().__init__(name=name)

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # One [source.n, target.n] factor per sample: samples do not mix.
        mean = s.float().flatten(1).mean(1)
        return mean.view(-1, 1, 1).expand(-1, self.source_n, self.target_n)

    def initialize_value(self):
        # The output depends only on the spikes; the value is a placeholder.
        return torch.ones(1)

    def prime_feature(self, connection, device, **kwargs) -> None:
        self.source_n = connection.source.n
        self.target_n = connection.target.n

        super().prime_feature(connection, device, **kwargs)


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
        :param nu: Learning rate for the learning rule
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension
        :param enforce_polarity: Will prevent synapses from changing signs if :code:`True`
        :param decay: Fraction of :code:`value` lost at each learning step, with or without a learning rule
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.

        Any further keyword arguments (e.g. ``x_tar``, ``mu``, ``tc_plus``) are
        forwarded to the learning rule when it is instantiated.
        """

        self.norm_frequency = norm_frequency
        self.enforce_polarity = enforce_polarity
        if norm_frequency == "time step":
            # Normalization mutates ``value`` on every compute; the connection
            # runs ``defer`` after the fold has consumed the pre-normalization
            # value (this avoids cloning the full matrix every step).
            self.is_static = False
            self.defer = lambda: self.normalize(time_step_norm=True)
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

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        if self.enforce_polarity:
            pos_mask = ~torch.logical_xor(self.value > 0, self.positive_mask)
            neg_mask = ~torch.logical_xor(self.value < 0, ~self.positive_mask)
            # In place: the learning rule holds this same tensor.
            self.value *= torch.logical_or(pos_mask, neg_mask)
            self.value[~pos_mask] = 0.0001
            self.value[~neg_mask] = -0.0001

        return self.value

    def prime_feature(self, connection, device, **kwargs) -> None:
        #### Initialize value ####
        if self.value is None:
            self.initialize_value = lambda: torch.rand(
                connection.source.n, connection.target.n
            )

        super().prime_feature(
            connection, device, enforce_polarity=self.enforce_polarity, **kwargs
        )
        if self.enforce_polarity:
            self.positive_mask = ((self.value > 0).sum(1) / self.value.shape[1]) > 0.5
            tmp = torch.zeros_like(self.value)
            tmp[self.positive_mask, :] = 1
            self.positive_mask = tmp.bool()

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
        :param value: Values to add to the signals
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

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Additive offset added to every synapse (independent of the spikes).
        return self.value

    def prime_feature(self, connection, device, **kwargs) -> None:
        #### Initialize value ####
        if self.value is None:
            self.initialize_value = lambda: torch.rand(
                connection.source.n, connection.target.n
            )

        super().prime_feature(connection, device, **kwargs)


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

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        return self.value

    def prime_feature(self, connection, device, **kwargs) -> None:
        #### Initialize value ####
        if self.value is None:
            self.initialize_value = lambda: torch.clamp(
                torch.sign(
                    torch.randint(-1, +2, (connection.source.n, connection.target.n))
                ),
                self.range[0],
                self.range[1],
            )

        super().prime_feature(connection, device, **kwargs)


class Degradation(AbstractFeature):
    def __init__(
        self,
        name: str,
        value: Union[torch.Tensor, float, int] = None,
        value_dtype: torch.dtype = torch.float32,
        degrade_function: callable = None,
        parent_feature: Optional[AbstractFeature] = None,
        sparse: Optional[bool] = False,
        batch_size: int = 1,
    ) -> None:
        # language=rst
        """
        Degrades propagating spikes according to :code:`degrade_function`.
        Note: If :code:`parent_feature` is provided, it will override :code:`value`.

        :param name: Name of the feature
        :param value: Value used to degrade feature
        :param value_dtype: Data type for :code:`value` tensor
        :param degrade_function: Callable function which takes a single argument (:code:`value`) and returns a tensor or
            constant to be *subtracted* from the propagating spikes.
        :param parent_feature: Parent feature with desired :code:`value` to inherit
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        # Note: parent_feature will override value. See abstract constructor
        super().__init__(
            name=name,
            value=value,
            value_dtype=value_dtype,
            parent_feature=parent_feature,
            sparse=sparse,
            batch_size=batch_size,
        )

        self.degrade_function = degrade_function

    # Degradation is subtractive: folded as ``B <- B - degrade_function(value)``.
    op = "sub"

    def compute(self, s) -> Union[torch.Tensor, float, int]:
        # Subtractive offset (via degrade_function) applied to every synapse.
        if self.degrade_function is not None:
            return self.degrade_function(self.value)
        return self.value


class _AdaptationState:
    # The adaptation features' state besides ``value``, saved in the state_dict by
    # MulticompartmentConnection (``feature.<name>.<key>``).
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


class AdaptationBaseSynapsHistory(_AdaptationState, AbstractFeature):
    # Value evolves with the spike history every step; never cacheable.
    is_static = False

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
        :param ann_values: Values to be use to build an ANN that will adapt the connectivity of the layer.
        :param value: Values to be use to build an initial mask for the synapses.
        :param const_update_rate: The mask upatate rate of the ANN decision.
        :param const_decay: The spontaneous activation of the synapses.
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """

        self.value_dtype = value_dtype
        value = value.to(self.value_dtype)

        # Define the ANN
        class ANN(nn.Module):
            def __init__(self, input_size, hidden_size, output_size):
                super(ANN, self).__init__()
                self.fc1 = nn.Linear(input_size, hidden_size, bias=False)
                self.fc2 = nn.Linear(hidden_size, output_size, bias=False)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = torch.tanh(self.fc2(x))  # MUST HAVE output between -1 and 1
                return x

        self.init_value = value.clone().detach()  # initial mask
        self.mask = value  # final decision of the ANN
        value = torch.zeros_like(value)  # initial mask
        self.ann = ANN(ann_values[0].shape[0], ann_values[0].shape[1], 1)

        # load weights from ann_values
        with torch.no_grad():
            self.ann.fc1.weight.data = ann_values[0]
            self.ann.fc2.weight.data = ann_values[1]
        self.ann.to(ann_values[0].device)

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
            value=value,
            value_dtype=self.value_dtype,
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
            if self.sparse:
                flat_conn_spikes = conn_spikes.to_dense().flatten()
            else:
                flat_conn_spikes = conn_spikes.flatten()
            self.spike_buffer[:, self.counter % self.spike_buffer.shape[1]] = (
                flat_conn_spikes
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

            # self.mask = torch.clamp(self.mask, -1, 1)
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


class AdaptationBaseOtherSynaps(_AdaptationState, AbstractFeature):
    # Value evolves with the spike history every step; never cacheable.
    is_static = False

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
        :param ann_values: Values to be use to build an ANN that will adapt the connectivity of the layer.
        :param value: Values to be use to build an initial mask for the synapses.
        :param value_dtype: Data type for :code:`value` tensor
        :param const_update_rate: The mask upatate rate of the ANN decision.
        :param const_decay: The spontaneous activation of the synapses.
        :param sparse: Should :code:`value` parameter be sparse tensor or not
        :param batch_size: Mini-batch size.
        """
        self.value_dtype = value_dtype
        value = value.to(self.value_dtype)

        # Define the ANN
        class ANN(nn.Module):
            def __init__(self, input_size, hidden_size, output_size):
                super(ANN, self).__init__()
                self.fc1 = nn.Linear(input_size, hidden_size, bias=False)
                self.fc2 = nn.Linear(hidden_size, output_size, bias=False)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = torch.tanh(self.fc2(x))  # MUST HAVE output between -1 and 1
                return x

        self.init_value = value.clone().detach()  # initial mask
        self.mask = value  # final decision of the ANN
        value = torch.zeros_like(value)  # initial mask
        self.ann = ANN(ann_values[0].shape[0], ann_values[0].shape[1], 1)

        # load weights from ann_values
        with torch.no_grad():
            self.ann.fc1.weight.data = ann_values[0]
            self.ann.fc2.weight.data = ann_values[1]
        self.ann.to(ann_values[0].device)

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
            value=value,
            value_dtype=self.value_dtype,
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
            if self.sparse:
                flat_conn_spikes = conn_spikes.to_dense().flatten()
            else:
                flat_conn_spikes = conn_spikes.flatten()
            self.spike_buffer[:, self.counter % self.spike_buffer.shape[1]] = (
                flat_conn_spikes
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

            # self.mask = torch.clamp(self.mask, -1, 1)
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
        pass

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
    learns once per step.
    """

    drives_update = True

    def __init__(
        self,
        name: str,
        parent_feature: AbstractFeature,
    ) -> None:
        super().__init__(name, parent_feature)

        self.sub_feature = self.parent.update
