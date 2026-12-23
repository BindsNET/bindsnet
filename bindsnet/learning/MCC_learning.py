import warnings
from abc import ABC, abstractmethod
from typing import Optional, Sequence, Union

import numpy as np
import torch

from ..network.nodes import SRM0Nodes
from ..network.topology import (
    AbstractMulticompartmentConnection,
    MulticompartmentConnection,
)
from ..utils import im2col_indices


def _dense_outer_update_ok(rule, w: torch.Tensor) -> bool:
    # language=rst
    """
    Whether a rule's ``[batch, source.n] x [batch, target.n]`` outer-product
    update can be applied with a single fused ``w.addmm_`` call: dense float32
    weights and one of the two default batch reductions (``torch.squeeze`` for
    batch size 1, ``torch.sum`` otherwise), both equal to the matrix product's
    contraction over the batch dimension.
    """
    return (
        isinstance(w, torch.Tensor)
        and not w.is_sparse
        and w.dtype == torch.float32
        and rule.reduction in (torch.squeeze, torch.sum)
    )


def _reduce_batch(reduction, x: torch.Tensor) -> torch.Tensor:
    # language=rst
    """
    Reduce per-sample updates ``x`` (``[batch, ...]``) over the batch. The default
    ``torch.squeeze`` (chosen for batch size 1) means a sum over a larger batch, as
    in the fused dense path; for one sample both are exact.
    """
    if reduction is not torch.squeeze:
        return reduction(x, dim=0)
    return x[0] if len(x) == 1 else x.sum(0)


def _add_to_feature(value: torch.Tensor, update: torch.Tensor) -> None:
    # language=rst
    """
    ``value += update`` for a batch-reduced ``update``. A sparse value has shape
    ``[copies, src, tgt]``: one copy shared by the batch, or one per sample. Every copy
    gets the same update, so sparse weights learn as the dense (shared) weights do.
    """
    if value.is_sparse:
        update = update.expand(value.shape).to_sparse()
    value += update


def _batch_outer(a: torch.Tensor, b: torch.Tensor, reduction) -> torch.Tensor:
    # language=rst
    """
    ``reduction(bmm(a[:, :, None], b[:, None, :]), dim=0)``: the batch of outer
    products of ``a`` (``[batch, n]``) and ``b`` (``[batch, m]``) reduced over the
    batch. For the two default reductions this is the single matmul ``a^T b``.
    """
    if reduction in (torch.squeeze, torch.sum):
        return a.t() @ b
    return reduction(torch.bmm(a.unsqueeze(2), b.unsqueeze(1)), dim=0)


class MCC_LearningRule(ABC):
    # language=rst
    """
    Abstract base class for learning rules.
    """

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[float, int, torch.Tensor],
        range: Optional[Union[list, tuple]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        enforce_polarity: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Abstract constructor for the ``LearningRule`` object.

        :param connection: An ``AbstractConnection`` object.
        :param feature_value: Value(s) to be updated. Can be only tensor (scalar currently not supported)
        :param range: Allowed range for :code:`feature_value`
        :param nu: Single or pair of learning rates for pre- and post-synaptic events.
        :param reduction: Method for reducing parameter updates along the batch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        :param enforce_polarity: Will prevent synapses from changing signs if :code:`True`
        """
        # Connection parameters.
        self.connection = connection
        self.source = connection.source
        self.target = connection.target
        self.feature_value = feature_value
        self.enforce_polarity = enforce_polarity
        self.min, self.max = range

        # Learning rate(s).
        if nu is None:
            nu = [0.2, 0.1]
        elif isinstance(nu, (float, int)):
            nu = [nu, nu]

        # Keep track of polarities
        if enforce_polarity:
            self.polarities = torch.sign(self.feature_value)

        self.nu = torch.zeros(2, dtype=torch.float)
        self.nu[0] = nu[0]
        self.nu[1] = nu[1]

        if (self.nu == torch.zeros(2)).all() and not isinstance(self, NoOp):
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
        self.decay = 1.0 - decay if decay else 1.0

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Abstract method for a learning rule update.
        """

        # Implement decay (self.decay == 1.0 is the no-op default; skip the
        # full-matrix multiply in that case).
        if self.decay != 1.0:
            self.feature_value *= self.decay

        # Enforce polarities
        if self.enforce_polarity:
            polarity_swaps = self.polarities == torch.sign(self.feature_value)
            self.feature_value[polarity_swaps == 0] = 0

        # Bound weights.
        if ((self.min is not None) or (self.max is not None)) and not isinstance(
            self, NoOp
        ):
            if self.feature_value.is_sparse:
                # In place: the feature (and compute()) holds this same tensor.
                self.feature_value.copy_(
                    self.feature_value.to_dense().clamp_(self.min, self.max).to_sparse()
                )
            else:
                self.feature_value.clamp_(self.min, self.max)

    @abstractmethod
    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the feature.
        """
        pass


class NoOp(MCC_LearningRule):
    # language=rst
    """
    No learning: the feature only decays, if ``decay`` is set.
    """

    # Also the state of rules pickled before they were set in ``__init__``.
    feature_value = None
    decay = 1.0

    def __init__(self, feature_value=None, decay: float = 0.0, **kwargs) -> None:
        # language=rst
        """
        :param feature_value: The value that decays.
        :param decay: Fraction of the value lost at each learning step.
        """
        if decay:
            self.feature_value = feature_value
            self.decay = 1.0 - decay

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Apply the decay. Without one nothing is done, and nothing is written.
        """
        if self.decay != 1.0:
            self.feature_value *= self.decay

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the feature.
        """
        pass


class PostPre(MCC_LearningRule):
    # language=rst
    """
    Simple STDP rule involving both pre- and post-synaptic spiking activity. By default,
    pre-synaptic update is negative and the post-synaptic update is positive. Same
    equations as ``bindsnet.learning.PostPre`` (Morrison et al. 2008, eqs. 13-14): the
    update is a per-spike increment and does not depend on the simulation step ``dt``.
    """

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[torch.Tensor, float, int],
        range: Optional[Sequence[float]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        enforce_polarity: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``PostPre`` learning rule.

        :param connection: An ``AbstractConnection`` object whose weights the
            ``PostPre`` learning rule will modify.
        :param feature_value: The object which will be altered
        :param range: The domain for the feature
        :param nu: Single or pair of learning rates for pre- and post-synaptic events.
        :param reduction: Method for reducing parameter updates along the batch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        :param enforce_polarity: Will prevent synapses from changing signs if :code:`True`

        Keyword arguments:
        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full
        """
        super().__init__(
            connection=connection,
            feature_value=feature_value,
            range=[-1, +1] if range is None else range,
            nu=nu,
            reduction=reduction,
            decay=decay,
            enforce_polarity=enforce_polarity,
            **kwargs,
        )

        assert self.source.traces and self.target.traces, (
            "Both pre- and post-synaptic nodes must record spike traces "
            "(use traces='True' on source/target layers)"
        )

        if isinstance(connection, (MulticompartmentConnection)):
            self.update = self._connection_update
        # elif isinstance(connection, Conv2dConnection):
        #     self.update = self._conv2d_connection_update
        else:
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )

        # Initialize variables for average update and continues update
        self.average_update = kwargs.get("average_update", 0)
        self.continues_update = kwargs.get("continues_update", False)

        if self.average_update > 0:
            self.average_buffer_pre = torch.zeros(
                self.average_update,
                *self.feature_value.shape,
                device=self.feature_value.device,
            )
            self.average_buffer_post = torch.zeros_like(self.average_buffer_pre)
            self.average_buffer_index_pre = 0
            self.average_buffer_index_post = 0

    def _connection_update(self, **kwargs) -> None:
        # language=rst
        """
        Post-pre learning rule for ``Connection`` subclass of ``AbstractConnection``
        class.
        """
        batch_size = self.source.batch_size
        w = self.feature_value

        if self.average_update == 0 and _dense_outer_update_ok(self, w):
            # Fused path: ``w += alpha * s^T @ x`` folds the outer product, the
            # batch reduction and the in-place update into one ``addmm_`` call,
            # so no ``[batch, source.n, target.n]`` temporary is allocated. The
            # learning rate is applied to the ``[batch, n]`` factor first (as in
            # the un-fused formula) and spikes are exactly 0/1, so for batch
            # size 1 the result is bit-identical.
            if self.nu[0]:
                source_s = self.source.s.view(batch_size, -1).float()
                target_x = self.target.x.view(batch_size, -1) * self.nu[0]
                w.addmm_(source_s.t(), target_x, alpha=-1.0)
            if self.nu[1]:
                target_s = self.target.s.view(batch_size, -1).float() * self.nu[1]
                source_x = self.source.x.view(batch_size, -1)
                w.addmm_(source_x.t(), target_s, alpha=1.0)
            super().update()
            return

        # Pre-synaptic update.
        if self.nu[0]:
            source_s = self.source.s.view(batch_size, -1).unsqueeze(2).float()
            target_x = self.target.x.view(batch_size, -1).unsqueeze(1) * self.nu[0]

            if self.average_update > 0:
                self.average_buffer_pre[self.average_buffer_index_pre] = _reduce_batch(
                    self.reduction, torch.bmm(source_s, target_x)
                )

                self.average_buffer_index_pre = (
                    self.average_buffer_index_pre + 1
                ) % self.average_update

                if self.continues_update or self.average_buffer_index_pre == 0:
                    _add_to_feature(
                        self.feature_value,
                        torch.mean(self.average_buffer_pre, dim=0).neg_(),
                    )
            else:
                if self.feature_value.is_sparse:
                    _add_to_feature(
                        self.feature_value,
                        _reduce_batch(
                            self.reduction, torch.bmm(source_s, target_x)
                        ).neg_(),
                    )
                else:
                    self.feature_value -= self.reduction(
                        torch.bmm(source_s, target_x), dim=0
                    )
            del source_s, target_x

        # Post-synaptic update.
        if self.nu[1]:
            target_s = (
                self.target.s.view(batch_size, -1).unsqueeze(1).float() * self.nu[1]
            )
            source_x = self.source.x.view(batch_size, -1).unsqueeze(2)

            if self.average_update > 0:
                self.average_buffer_post[self.average_buffer_index_post] = (
                    _reduce_batch(self.reduction, torch.bmm(source_x, target_s))
                )

                self.average_buffer_index_post = (
                    self.average_buffer_index_post + 1
                ) % self.average_update

                if self.continues_update or self.average_buffer_index_post == 0:
                    _add_to_feature(
                        self.feature_value, torch.mean(self.average_buffer_post, dim=0)
                    )
            else:
                if self.feature_value.is_sparse:
                    _add_to_feature(
                        self.feature_value,
                        _reduce_batch(self.reduction, torch.bmm(source_x, target_s)),
                    )
                else:
                    self.feature_value += self.reduction(
                        torch.bmm(source_x, target_s), dim=0
                    )
            del source_x, target_s

        super().update()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear the moving-average buffers so a new episode does not average over
        updates accumulated during the previous one.
        """

        if self.average_update > 0:
            self.average_buffer_pre.zero_()
            self.average_buffer_post.zero_()
            self.average_buffer_index_pre = 0
            self.average_buffer_index_post = 0


class Hebbian(MCC_LearningRule):
    # language=rst
    """
    Simple Hebbian learning rule. Pre- and post-synaptic updates are both positive.
    """

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[torch.Tensor, float, int],
        range: Optional[Sequence[float]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``Hebbian`` learning rule.

        :param connection: An ``AbstractConnection`` object whose weights the
            ``Hebbian`` learning rule will modify.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events.
        :param reduction: Method for reducing parameter updates along the batch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        """
        super().__init__(
            connection=connection,
            feature_value=feature_value,
            range=[-1, +1] if range is None else range,
            nu=nu,
            reduction=reduction,
            decay=decay,
            **kwargs,
        )

        assert (
            self.source.traces and self.target.traces
        ), "Both pre- and post-synaptic nodes must record spike traces."

        if isinstance(connection, MulticompartmentConnection):
            self.update = self._connection_update
            self.feature_value = feature_value
        # elif isinstance(connection, Conv2dConnection):
        #     self.update = self._conv2d_connection_update
        else:
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )

    def _connection_update(self, **kwargs) -> None:
        # language=rst
        """
        Hebbian learning rule for ``Connection`` subclass of ``AbstractConnection``
        class.
        """

        # Add polarities back to feature after updates
        if self.enforce_polarity:
            self.feature_value.abs_()

        batch_size = self.source.batch_size

        if _dense_outer_update_ok(self, self.feature_value):
            # Fused path (see ``PostPre._connection_update``).
            source_s = self.source.s.view(batch_size, -1).float()
            source_x = self.source.x.view(batch_size, -1)
            target_s = self.target.s.view(batch_size, -1).float()
            target_x = self.target.x.view(batch_size, -1)
            self.feature_value.addmm_(source_s.t(), target_x * self.nu[0], alpha=1.0)
            self.feature_value.addmm_(source_x.t(), target_s * self.nu[1], alpha=1.0)
        else:
            source_s = self.source.s.view(batch_size, -1).unsqueeze(2).float()
            source_x = self.source.x.view(batch_size, -1).unsqueeze(2)
            target_s = self.target.s.view(batch_size, -1).unsqueeze(1).float()
            target_x = self.target.x.view(batch_size, -1).unsqueeze(1)

            # Pre-synaptic update.
            update = _reduce_batch(self.reduction, torch.bmm(source_s, target_x))
            _add_to_feature(self.feature_value, self.nu[0] * update)

            # Post-synaptic update.
            update = _reduce_batch(self.reduction, torch.bmm(source_x, target_s))
            _add_to_feature(self.feature_value, self.nu[1] * update)

        # Add polarities back to feature after updates
        if self.enforce_polarity:
            self.feature_value *= self.polarities

        super().update()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Nothing to reset: the rule holds no state between steps, deriving each
        update from the layers' current spikes and traces.
        """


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

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[torch.Tensor, float, int],
        range: Optional[Sequence[float]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for the ``DiehlAndCook`` learning rule.

        :param connection: A ``MulticompartmentConnection`` whose weight feature the
            rule will modify.
        :param feature_value: The weight tensor.
        :param range: ``[w_min, w_max]``; ``w_max`` must be finite.
        :param nu: Learning rate :math:`\\eta`. A pair is accepted for API symmetry;
            only the second (post-synaptic) entry is used.
        :param reduction: Method for reducing parameter updates along the batch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.

        Keyword arguments:

        :param float x_tar: Target pre-synaptic trace :math:`x_\\text{tar}` (default 0).
        :param float mu: Weight-dependence exponent :math:`\\mu` (default 1).
        """
        super().__init__(
            connection=connection,
            feature_value=feature_value,
            range=[0.0, 1.0] if range is None else range,
            nu=nu,
            reduction=reduction,
            decay=decay,
            **kwargs,
        )

        assert self.source.traces, "Pre-synaptic nodes must record spike traces."
        assert self.max is not None and np.isfinite(
            self.max
        ), "DiehlAndCook needs a finite upper weight bound (range[1] = w_max)."

        if isinstance(connection, MulticompartmentConnection):
            self.update = self._connection_update
        else:
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )

        self.x_tar = float(kwargs.get("x_tar", 0.0))
        self.mu = float(kwargs.get("mu", 1.0))

    def _connection_update(self, **kwargs) -> None:
        # language=rst
        """
        ``w += eta * ((x_pre - x_tar) outer s_post) * (w_max - w) ** mu`` reduced
        over the batch.
        """
        if not self.nu[1]:
            super().update()
            return
        batch_size = self.source.batch_size
        w = self.feature_value
        source_x = self.source.x.view(batch_size, -1) - self.x_tar
        target_s = self.target.s.view(batch_size, -1).float()
        outer = _batch_outer(source_x, target_s, self.reduction)
        factor = self.max - (w.to_dense() if w.is_sparse else w)
        if self.mu != 1.0:
            factor = factor.clamp(min=0.0) ** self.mu
        if w.is_sparse:
            _add_to_feature(w, self.nu[1] * outer * factor)
        else:
            w += self.nu[1] * outer * factor
        super().update()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Nothing to reset: the rule holds no state between steps, deriving each
        update from the source trace, the target spikes and the current weight.
        """


class MSTDP(MCC_LearningRule):
    # language=rst
    """
    Reward-modulated STDP. Adapted from `(Florian 2007)
    <https://florian.io/papers/2007_Florian_Modulated_STDP.pdf>`_.

    Same formula as ``learning.MSTDP``, in other steps, so the weights of the two differ
    in the last digits. In a long run a spike can then move, and the two runs part. In
    test runs on random input this did not happen before step 3,036 with one sample, 212
    with 16 and 109 with 64. ``learning.MSTDP`` parts from a double-precision run in the
    same way.
    """

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[torch.Tensor, float, int],
        range: Optional[Sequence[float]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        enforce_polarity: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``MSTDP`` learning rule.

        :param connection: An ``AbstractConnection`` object whose weights the ``MSTDP``
            learning rule will modify.
        :param feature_value: The object which will be altered
        :param range: The domain for the feature
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        :param enforce_polarity: Will prevent synapses from changing signs if :code:`True`

        Keyword arguments:

        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full

        :param tc_plus: Time constant for pre-synaptic firing trace.
        :param tc_minus: Time constant for post-synaptic firing trace.
        """
        super().__init__(
            connection=connection,
            feature_value=feature_value,
            range=[-1, +1] if range is None else range,
            nu=nu,
            reduction=reduction,
            decay=decay,
            enforce_polarity=enforce_polarity,
            **kwargs,
        )

        if isinstance(connection, (MulticompartmentConnection)):
            self.update = self._connection_update
        # elif isinstance(connection, Conv2dConnection):
        #     self.update = self._conv2d_connection_update
        else:
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )

        self.tc_plus = torch.tensor(kwargs.get("tc_plus", 20.0))
        self.tc_minus = torch.tensor(kwargs.get("tc_minus", 20.0))

        # State the update path fills in lazily, because it needs the batch
        # size and device that only the first update knows: P+/P-, the previous
        # step's spikes kept by the fast path for its rank-1 update, and the
        # dense path's eligibility. None means "not built yet", which is also
        # the state ``reset_state_variables`` restores.
        self.p_plus = None
        self.p_minus = None
        self._prev_source_s = None
        self._prev_target_s = None
        self.eligibility = None

        # Initialize variables for average update and continues update
        self.average_update = kwargs.get("average_update", 0)
        self.continues_update = kwargs.get("continues_update", False)

        if self.average_update > 0:
            self.average_buffer = torch.zeros(
                self.average_update,
                *self.feature_value.shape,
                device=self.feature_value.device,
            )
            self.average_buffer_index = 0

    def _connection_update(self, **kwargs) -> None:
        # language=rst
        """
        MSTDP learning rule for ``Connection`` subclass of ``AbstractConnection`` class.

        Keyword arguments:

        :param Union[float, torch.Tensor] reward: Reward signal from reinforcement
        learning task.
            A per-sample reward has shape ``[batch, 1, 1]``.
        :param float a_plus: Learning rate (post-synaptic).
        :param float a_minus: Learning rate (pre-synaptic).
        """
        batch_size = self.source.batch_size

        # Initialize eligibility, P^+, and P^-.
        if self.p_plus is None:
            self.p_plus = torch.zeros(
                # batch_size, *self.source.shape, device=self.source.s.device
                batch_size,
                self.source.n,
                device=self.source.s.device,
            )
        if self.p_minus is None:
            self.p_minus = torch.zeros(
                # batch_size, *self.target.shape, device=self.target.s.device
                batch_size,
                self.target.n,
                device=self.target.s.device,
            )
        # Reshape pre- and post-synaptic spikes.
        source_s = self.source.s.view(batch_size, -1).float()
        target_s = self.target.s.view(batch_size, -1).float()

        # Reward from current time step
        reward = kwargs["reward"]

        # Build learning-rate and decay tensors, cached on (dt, device) so a
        # change to either (network.dt edits, .to(device) moves) recomputes them.
        dev = self.feature_value.device
        dt = float(self.connection.dt)
        if getattr(self, "_decay_key", None) != (dt, dev):
            self._decay_key = (dt, dev)
            self._a_plus_default = torch.tensor(1.0, device=dev)
            self._a_minus_default = torch.tensor(-1.0, device=dev)
            self._decay_plus = torch.exp(-dt / self.tc_plus.to(dev))
            self._decay_minus = torch.exp(-dt / self.tc_minus.to(dev))
        a_plus = kwargs.get("a_plus", None)
        a_plus = (
            self._a_plus_default
            if a_plus is None
            else torch.as_tensor(a_plus, device=self.feature_value.device)
        )
        a_minus = kwargs.get("a_minus", None)
        a_minus = (
            self._a_minus_default
            if a_minus is None
            else torch.as_tensor(a_minus, device=self.feature_value.device)
        )

        # With no averaging and the standard batch reductions (squeeze for
        # batch size 1, sum otherwise), the [batch, src, tgt] eligibility never
        # needs to be materialized: its batch reduction is a sum of two matrix
        # products applied to the weights directly. The eligibility of the past
        # timestep is outer(p_plus, target_s) + outer(source_s, p_minus), with
        # p_plus/p_minus still holding their previous-step values here.
        fast = (
            self.average_update == 0
            and self.reduction in (torch.squeeze, torch.sum)
            and not self.feature_value.is_sparse
        )
        if fast:
            if self._prev_target_s is not None:
                if isinstance(reward, torch.Tensor):
                    # Keep reward on-device (no host sync for tensor rewards).
                    p_plus, source_prev = self.p_plus, self._prev_source_s
                    if reward.dim() == 3 and reward.shape[1:] == (1, 1):
                        # One reward per sample: weigh each sample's rows with it.
                        r = reward.view(-1, 1).to(p_plus)
                        p_plus, source_prev, reward = p_plus * r, source_prev * r, 1.0
                    update = (
                        p_plus.t() @ self._prev_target_s
                        + source_prev.t() @ self.p_minus
                    )
                    self.feature_value += (self.nu[0].to(dev) * reward) * update
                else:
                    alpha = float(self.nu[0]) * reward
                    if alpha != 0.0:
                        if batch_size == 1:
                            self.feature_value.addmm_(
                                self.p_plus.t(), self._prev_target_s, alpha=alpha
                            )
                            self.feature_value.addmm_(
                                self._prev_source_s.t(), self.p_minus, alpha=alpha
                            )
                        else:
                            # Both products in one call, so the weights are rounded
                            # once per step. Two calls round twice: over a batch of 64
                            # the error grew to 1.5 times that of ``learning.MSTDP``.
                            # With one sample it stays within 1.15 times, and two
                            # calls are faster. (Measured on CUDA and on MKL's normal
                            # paths. With MKL_CBWR=COMPATIBLE one call can round as
                            # badly as two.)
                            self.feature_value.addmm_(
                                torch.cat((self.p_plus, self._prev_source_s)).t(),
                                torch.cat((self._prev_target_s, self.p_minus)),
                                alpha=alpha,
                            )
        else:
            # Dense-eligibility path: averaging buffers, custom reductions, or
            # sparse weights.
            if self.eligibility is None:
                self.eligibility = torch.zeros(
                    batch_size,
                    self.source.n,
                    self.target.n,
                    device=self.feature_value.device,
                )

            # Compute weight update based on the eligibility value of the past timestep.
            update = _reduce_batch(self.reduction, reward * self.eligibility)

            if self.average_update > 0:
                self.average_buffer[self.average_buffer_index] = update
                self.average_buffer_index = (
                    self.average_buffer_index + 1
                ) % self.average_update

                if self.continues_update or self.average_buffer_index == 0:
                    update = torch.mean(self.average_buffer, dim=0)
                    _add_to_feature(self.feature_value, self.nu[0] * update)
            else:
                _add_to_feature(self.feature_value, self.nu[0] * update)

        # Update P^+ and P^- values.
        self.p_plus *= self._decay_plus
        self.p_plus += a_plus * source_s
        self.p_minus *= self._decay_minus
        self.p_minus += a_minus * target_s

        if fast:
            # Keep this step's spikes for the next step's rank-1 update.
            self._prev_source_s = source_s.clone()
            self._prev_target_s = target_s.clone()
        else:
            # Calculate point eligibility value.
            self.eligibility = torch.bmm(
                self.p_plus.unsqueeze(2), target_s.unsqueeze(1)
            ) + torch.bmm(source_s.unsqueeze(2), self.p_minus.unsqueeze(1))

        super().update()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear every variable that carries across time steps, so a new episode
        starts from the same state as a freshly-built rule.
        """

        for state in (self.eligibility, self.p_plus, self.p_minus):
            if state is not None:
                state.zero_()
        if self.average_update > 0:
            self.average_buffer.zero_()
            self.average_buffer_index = 0
        # The fast path keeps the previous step's spikes to build the next
        # rank-1 update. Drop them, or the first step of a new episode pairs
        # with the last step of the old one.
        self._prev_source_s = None
        self._prev_target_s = None


class MSTDPET(MCC_LearningRule):
    # language=rst
    """
    Reward-modulated STDP with eligibility trace. Adapted from
    `(Florian 2007) <https://florian.io/papers/2007_Florian_Modulated_STDP.pdf>`_.
    """

    def __init__(
        self,
        connection: AbstractMulticompartmentConnection,
        feature_value: Union[torch.Tensor, float, int],
        range: Optional[Sequence[float]] = None,
        nu: Optional[Union[float, Sequence[float]]] = None,
        reduction: Optional[callable] = None,
        decay: float = 0.0,
        enforce_polarity: bool = False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for ``MSTDPET`` learning rule.

        :param connection: An ``AbstractConnection`` object whose weights the
            ``MSTDPET`` learning rule will modify.
        :param feature_value: The object which will be altered
        :param range: The domain for the feature
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param decay: Coefficient controlling rate of decay of the weights each iteration.
        :param enforce_polarity: Will prevent synapses from changing signs if :code:`True`

        Keyword arguments:

        :param float tc_plus: Time constant for pre-synaptic firing trace.
        :param float tc_minus: Time constant for post-synaptic firing trace.
        :param float tc_e_trace: Time constant for the eligibility trace.
        :param average_update: Number of updates to average over, 0=No averaging, x=average over last x updates
        :param continues_update: If True, the update will be applied after every update, if False, only after the average_update buffer is full

        """
        super().__init__(
            connection=connection,
            feature_value=feature_value,
            range=[-1, +1] if range is None else range,
            nu=nu,
            reduction=reduction,
            decay=decay,
            enforce_polarity=enforce_polarity,
            **kwargs,
        )

        if isinstance(connection, (MulticompartmentConnection)):
            self.update = self._connection_update
        # elif isinstance(connection, Conv2dConnection):
        #     self.update = self._conv2d_connection_update
        else:
            raise NotImplementedError(
                "This learning rule is not supported for this Connection type."
            )

        self.tc_plus = torch.tensor(
            kwargs.get("tc_plus", 20.0)
        )  # How long pos reinforcement effects weights
        self.tc_minus = torch.tensor(
            kwargs.get("tc_minus", 20.0)
        )  # How long neg reinforcement effects weights
        self.tc_e_trace = torch.tensor(
            kwargs.get("tc_e_trace", 25.0)
        )  # How long trace effects weights
        # Per-sample state ([batch, ...]), created on the first update.
        self.p_plus = None
        self.p_minus = None
        self.eligibility = None
        self.eligibility_trace = None

        # Initialize variables for average update and continues update
        self.average_update = kwargs.get("average_update", 0)
        self.continues_update = kwargs.get("continues_update", False)
        if self.average_update > 0:
            self.average_buffer = torch.zeros(
                self.average_update,
                *self.feature_value.shape,
                device=self.feature_value.device,
            )
            self.average_buffer_index = 0

    # @profile
    def _connection_update(self, **kwargs) -> None:
        # language=rst
        """
        MSTDPET learning rule for ``Connection`` subclass of ``AbstractConnection``
        class.

        Keyword arguments:

        :param Union[float, torch.Tensor] reward: Reward signal from reinforcement
            learning task.
            A per-sample reward has shape ``[batch, 1, 1]``.
        :param float a_plus: Learning rate (post-synaptic).
        :param float a_minus: Learning rate (pre-synaptic).
        """
        # Reshape pre- and post-synaptic spikes.
        batch_size = self.source.batch_size
        source_s = self.source.s.view(batch_size, -1).float()
        target_s = self.target.s.view(batch_size, -1).float()

        # Parse keyword arguments.
        reward = kwargs["reward"]

        dev = self.feature_value.device
        if self.p_plus is None or self.p_plus.size(0) != batch_size:
            n_pre, n_post = self.source.n, self.target.n
            self.p_plus = torch.zeros(batch_size, n_pre, device=dev)
            self.p_minus = torch.zeros(batch_size, n_post, device=dev)
            self.eligibility = torch.zeros(batch_size, n_pre, n_post, device=dev)
            self.eligibility_trace = torch.zeros(batch_size, n_pre, n_post, device=dev)

        # Build learning-rate and decay tensors, cached on (dt, device) so a
        # change to either (network.dt edits, .to(device) moves) recomputes them.
        dt = float(self.connection.dt)
        if getattr(self, "_decay_key", None) != (dt, dev):
            self._decay_key = (dt, dev)
            self._a_plus_default = torch.tensor(1.0, device=dev)
            self._a_minus_default = torch.tensor(-1.0, device=dev)
            self._decay_plus = torch.exp(-dt / self.tc_plus.to(dev))
            self._decay_minus = torch.exp(-dt / self.tc_minus.to(dev))
            self._decay_e_trace = torch.exp(-dt / self.tc_e_trace.to(dev))
        a_plus = kwargs.get("a_plus", None)
        a_plus = (
            self._a_plus_default
            if a_plus is None
            else torch.as_tensor(a_plus, device=dev)
        )
        a_minus = kwargs.get("a_minus", None)
        a_minus = (
            self._a_minus_default
            if a_minus is None
            else torch.as_tensor(a_minus, device=dev)
        )

        # Calculate value of eligibility trace based on the value
        # of the point eligibility value of the past timestep.
        # Note: eligibility = [source.n, target.n] > 0 where source and target spiked
        # Note: high negs. ->
        self.eligibility_trace *= self._decay_e_trace  # Decay
        self.eligibility_trace += self.eligibility / self.tc_e_trace  # Additive changes
        # ^ Also effected by delay in last step

        # Compute weight update.

        # Weights are shared across the batch: reduce the per-sample updates (a
        # sparse value's per-sample copies all get the same update).
        update = self.nu[0] * self.connection.dt * reward * self.eligibility_trace
        update = _reduce_batch(self.reduction, update)

        if self.average_update > 0:
            self.average_buffer[self.average_buffer_index] = update
            self.average_buffer_index = (
                self.average_buffer_index + 1
            ) % self.average_update

            if self.continues_update or self.average_buffer_index == 0:
                _add_to_feature(
                    self.feature_value, torch.mean(self.average_buffer, dim=0)
                )
        else:
            _add_to_feature(self.feature_value, update)

        # Update P^+ and P^- values.
        self.p_plus *= self._decay_plus  # Decay
        self.p_plus += a_plus * source_s  # Scaled source spikes
        self.p_minus *= self._decay_minus  # Decay
        self.p_minus += a_minus * target_s  # Scaled target spikes

        # Notes:
        #
        # a_plus -> How much a spike in src contributes to the eligibility
        # a_minus -> How much a spike in trg contributes to the eligibility (neg)
        # p_plus -> +a_plus every spike, with decay
        # p_minus -> +a_minus every spike, with decay

        # Calculate point eligibility value (per sample).
        self.eligibility = torch.bmm(
            self.p_plus.unsqueeze(2), target_s.unsqueeze(1)
        ) + torch.bmm(source_s.unsqueeze(2), self.p_minus.unsqueeze(1))

        super().update()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Clear every variable that carries across time steps, so a new episode
        starts from the same state as a freshly-built rule.
        """

        for state in (
            self.eligibility,
            self.eligibility_trace,
            self.p_plus,
            self.p_minus,
        ):
            if state is not None:
                state.zero_()
        if self.average_update > 0:
            self.average_buffer.zero_()
            self.average_buffer_index = 0
