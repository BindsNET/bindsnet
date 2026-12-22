import warnings
from abc import ABC, abstractmethod
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import device
from torch.nn import Module, Parameter
from torch.nn.modules.utils import _pair, _triple

from bindsnet.network.nodes import Nodes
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
            setattr(module, name, torch.empty_like(state_dict[key]))
    else:
        setattr(module, name, None)


class AbstractConnection(ABC, Module):
    # language=rst
    """
    Abstract base method for connections between ``Nodes``.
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


class AbstractMulticompartmentConnection(ABC, Module):
    # language=rst
    """
    Abstract base method for connections between ``Nodes``.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        device: device,
        pipeline: list = None,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Constructor for abstract base class for connection objects.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param device: The device which the connection will run on
        :param pipeline: An ordered list of topology features to be used on the connection
        """

        super().__init__()

        #### General Assertions ####
        assert isinstance(source, Nodes), "Source is not a Nodes object"
        assert isinstance(target, Nodes), "Target is not a Nodes object"

        #### Assign class variables ####
        self.source = source
        self.target = target
        self.device = device
        self.pipeline = (
            [] if pipeline is None else pipeline
        )  # <- *Ordered* executables for features

        # Initialize feature index & prime
        self.feature_index = (
            {}
        )  # <- *Unordered* and named set of references for features
        for feature in self.pipeline:
            self.feature_index[feature.name] = feature
            feature.prime_feature(connection=self, device=self.device, **kwargs)
        self._check_sub_features()

    def _check_sub_features(self) -> None:
        # language=rst
        """
        A sub-feature (``Normalization``, ``Updating``) runs a method of its parent
        feature, which must be primed as an entry of the same pipeline.
        """
        for f in self.pipeline:
            parent = getattr(f, "parent", None)
            if parent is not None and not any(parent is g for g in self.pipeline):
                raise ValueError(
                    f"sub-feature {f.name!r}: its parent feature {parent.name!r} "
                    "must be in the same pipeline"
                )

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
        self._fold_cache = None
        self.pipeline.append(feature)
        feature.prime_feature(connection=self, device=self.device)
        self.feature_index[feature.name] = feature
        self._check_sub_features()

    def insert_pipeline(self, feature, index) -> None:
        # language=rst
        """
        insert a feature into the pipeline

        :param index: Index for where to insert the feature
        """
        self._fold_cache = None
        self.pipeline.insert(index, feature)
        feature.prime_feature(connection=self, device=self.device)
        self.feature_index[feature.name] = feature
        self._check_sub_features()

    def remove_pipeline(self, feature) -> None:
        # language=rst
        """
        remove a feature frome the pipeline

        :param feature: feature to be removed
        """
        self._fold_cache = None
        self.pipeline.remove(feature)
        del self.feature_index[feature.name]

    def _apply(self, fn, recurse=True):
        # language=rst
        """
        Relocate pipeline features (and their learning rules) along with the connection
        on ``.to()`` / ``.cuda()`` / ``.cpu()``.

        Feature tensors (e.g. ``Weight.value``) and the per-feature learning-rule state
        live on non-``Module`` objects in ``self.pipeline``, so they are not moved by
        ``torch.nn.Module._apply``. Without this, ``network.to(device)`` leaves them on
        their original device and ``compute``/``update`` raise a cpu/cuda device
        mismatch. The feature value is moved in place (via ``.data``) so it stays
        aliased to the learning rule's cached reference.
        """
        super()._apply(fn, recurse)
        for feature in self.pipeline:
            value = getattr(feature, "value", None)
            if isinstance(value, torch.Tensor):
                value.data = fn(value.data)
                self.device = value.device
            for attr, val in list(vars(feature).items()):
                if attr != "value" and isinstance(val, torch.Tensor):
                    setattr(feature, attr, fn(val))
            rule = getattr(feature, "learning_rule", None)
            if rule is not None:
                for attr, val in list(vars(rule).items()):
                    # feature_value is aliased to (the already-moved) feature.value.
                    if attr != "feature_value" and isinstance(val, torch.Tensor):
                        setattr(rule, attr, fn(val))
        return self


class Connection(AbstractConnection):
    # language=rst
    """
    Specifies synapses between one or two populations of neurons.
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


class MulticompartmentConnection(AbstractMulticompartmentConnection):
    # language=rst
    """
    Specifies synapses between one or two populations of neurons.
    """

    def __init__(
        self,
        source: Nodes,
        target: Nodes,
        device: device,
        pipeline: list = None,
        manual_update: bool = False,
        traces: bool = False,
        sparse_compute: bool = False,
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
            for itself. Ignored otherwise.
        """

        super().__init__(source, target, device, pipeline, **kwargs)
        self.traces = traces
        self.manual_update = manual_update
        if self.traces:
            self.activity = None

        self.sparse_compute = sparse_compute

        # Cached (a_eff, b_sum) for pipelines whose features are all static
        # (see AbstractFeature.is_static). Invalidated whenever a feature can
        # change: learning updates, normalize, reset, device/dtype moves.
        self._fold_cache = None

        # Window of recent outputs for CSRM targets (see compute_window).
        self.register_buffer("out_w", None)

    # Pipeline features are not submodules, so their values are saved and
    # loaded here, under "<prefix>feature.<feature name>".
    def _feature_values(self):
        # (key, tensor, feature, extra-state name or None) for every saved tensor.
        for f in self.pipeline:
            value = getattr(f, "value", None)  # sub-features have no value
            if isinstance(value, torch.Tensor):
                yield f"feature.{f.name}", value, f, None
                extra = getattr(f, "extra_state_tensors", None)
                for name, t in (extra() if extra else {}).items():
                    yield f"feature.{f.name}.{name}", t, f, name

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        names = [f.name for f in self.pipeline]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(
                f"pipeline feature names must be unique to save the state: {repeated}"
            )
        for key, value, _, _ in self._feature_values():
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
        _load_window(self, state_dict, prefix, "out_w")
        loaded, extras = set(), {}
        for key, value, feature, extra in list(self._feature_values()):
            key = prefix + key
            if key not in state_dict:
                if strict:
                    missing_keys.append(key)
                continue
            saved = state_dict[key]
            loaded.add(key)
            if (
                extra is None
                and saved.is_sparse
                and value.is_sparse
                and saved.dim() == value.dim() == 3
                and saved.shape[1:] == value.shape[1:]
                and saved.size(0) != value.size(0)
            ):
                # Another number of copies: up to 0.3.5 a sparse value was saved once
                # per sample. Copies that are equal, up to the rounding of their
                # normalization, become the shared one. Others are kept.
                copies = saved.to_dense()
                if torch.allclose(copies, copies[:1].expand_as(copies)):
                    copies = copies[:1]
                # Through ``.data``: rules hold the same tensor.
                value.data = copies.to(value.device, value.dtype).to_sparse()
            elif saved.shape != value.shape or saved.is_sparse != value.is_sparse:
                error_msgs.append(
                    f"size mismatch for {key}: copying a "
                    f"{'sparse' if saved.is_sparse else 'dense'} tensor of shape "
                    f"{tuple(saved.shape)} from checkpoint, the current one is "
                    f"{'sparse' if value.is_sparse else 'dense'} with shape "
                    f"{tuple(value.shape)}."
                )
            elif extra is None:
                with torch.no_grad():  # in place: rules hold the same tensor
                    value.copy_(saved)
            else:
                extras.setdefault(feature, {})[extra] = saved
        for feature, tensors in extras.items():
            feature.load_extra_state_tensors(tensors)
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

    def _apply(self, fn, recurse=True):
        self._fold_cache = None
        return super()._apply(fn, recurse)

    def compute(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Direct incoming spikes through the connection's feature pipeline.

        Each feature's ``compute`` returns its ``[source.n, target.n]`` value; how
        it folds is set by the feature's ``op`` (``"mul"`` default, ``"add"``,
        ``"sub"``). Folding the recurrence (start ``A = 1``, ``B = 0``):

        * ``mul`` factor ``a``: ``A <- a * A`` and ``B <- a * B``
        * ``add`` term  ``b``: ``B <- B + b``
        * ``sub`` term  ``b``: ``B <- B - b``

        ``B`` stays ``None`` (unallocated) unless an additive feature is present,
        so a purely multiplicative pipeline is exactly the single ``s @ A`` matmul.

        :param s: Incoming spikes, shape ``[batch, *source.shape]``.
        :return: Post-synaptic input, shape ``[batch, *target.shape]``.
        """
        s = s.view(s.size(0), self.source.n)

        deferred = None
        if self._fold_cache is not None:
            a_eff, b_sum = self._fold_cache
        else:
            # running product of multiplicative factors, [source.n, target.n]
            a_eff = None
            # running additive offset, [source.n, target.n]; None while still zero
            b_eff = None
            for f in self.pipeline:
                factor = f.compute(s)
                # Compute-time side effects (e.g. per-time-step weight
                # normalization) run after the fold has consumed this value.
                d = getattr(f, "defer", None)
                if d is not None:
                    deferred = [d] if deferred is None else deferred + [d]
                if factor is None:
                    # Side-effect-only pipeline entries (sub-features) fold as identity.
                    continue
                if isinstance(factor, torch.Tensor) and factor.is_sparse:
                    # Sparse feature values have shape [copies, src, tgt]. One copy,
                    # shared by the batch, densifies to the fold's [src, tgt] shape;
                    # one per sample stays [batch, src, tgt] and is applied per
                    # sample below.
                    factor = factor.to_dense()
                    if factor.size(0) == 1:
                        factor = factor.view(self.source.n, self.target.n)
                op = getattr(f, "op", "mul")
                if op == "mul":
                    a_eff = factor if a_eff is None else a_eff * factor
                    if b_eff is not None:
                        b_eff = b_eff * factor
                else:  # additive contribution: "add" -> +factor, "sub" -> -factor
                    term = factor if op == "add" else -factor
                    b_eff = term if b_eff is None else b_eff + term

            if a_eff is None:
                # Degenerate pipeline with no multiplicative feature: every source
                # neuron contributes with unit weight.
                a_eff = torch.ones(self.source.n, self.target.n, device=s.device)
            if not torch.is_floating_point(a_eff):
                a_eff = a_eff.float()

            # Additive terms apply to every synapse regardless of spikes, so
            # their contribution is the source-sum, a constant [target.n] row.
            b_sum = b_eff.sum(dim=-2) if b_eff is not None else None

            if all(getattr(f, "is_static", True) for f in self.pipeline):
                self._fold_cache = (a_eff, b_sum)

        # The gather pays for its ``nonzero()`` only where that sync is expensive
        # relative to the matmul: on CUDA it needs a large weight matrix to win;
        # on CPU there is no device sync, so it helps even at small sizes.
        use_gather = self.sparse_compute and (
            not a_eff.is_cuda or self.source.n * self.target.n >= 4_000_000
        )
        if a_eff.dim() == 3:  # one weight copy per sample (sparse, batch > 1)
            out = torch.bmm(s.unsqueeze(1).to(a_eff.dtype), a_eff).squeeze(1)
        elif use_gather:
            # Read only the rows of A for source neurons that spiked this step
            # (numerically identical; faster only when few are active).
            active = s.any(dim=0).nonzero(as_tuple=False).squeeze(1)
            if active.numel() == 0:
                out = torch.zeros(
                    s.size(0), a_eff.size(-1), device=a_eff.device, dtype=a_eff.dtype
                )
            else:
                out = s[:, active].to(a_eff.dtype) @ a_eff.index_select(0, active)
        else:
            out = s.to(a_eff.dtype) @ a_eff

        if b_sum is not None:
            out = out + b_sum

        if deferred is not None:
            for fn in deferred:
                fn()

        if self.traces:
            self.activity = out
        if out.size() != torch.Size([s.size(0), *self.target.shape]):
            return out.view(s.size(0), *self.target.shape)
        return out

    def compute_window(self, s: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Post-synaptic input for CSRM targets: the last ``target.res_window_size``
        outputs of :meth:`compute`, newest last, shape
        ``[batch, window, *target.shape]``. The pipeline runs once per step, on that
        step's spikes, so features with state advance once per step. Each past
        output keeps the weights of its own step (``Connection.compute_window``
        applies the current weights to past spikes instead; with static weights the
        two agree).

        :param s: Incoming spikes, shape ``[batch, *source.shape]``.
        """
        out = self.compute(s)
        if self.out_w is None or self.out_w.size(0) != s.size(0):
            self.out_w = torch.zeros(
                s.size(0),
                self.target.res_window_size,
                *self.target.shape,
                device=out.device,
                dtype=out.dtype,
            )
        self.out_w = torch.cat((self.out_w[:, 1:], out[:, None]), 1)
        return self.out_w

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Compute connection's update rule.
        """
        learning = kwargs.get("learning", False)
        if learning and not self.manual_update:
            # Pipeline learning. A feature driven by an ``Updating`` sub-feature
            # learns when that entry runs, so it is not updated a second time here.
            self._fold_cache = None
            driven = [
                f.parent for f in self.pipeline if getattr(f, "drives_update", False)
            ]
            for f in self.pipeline:
                if not any(f is d for d in driven):
                    f.update(**kwargs)

    def normalize(self) -> None:
        # language=rst
        """
        Normalize all features in the connection.
        """
        # Normalize pipeline features
        self._fold_cache = None
        for f in self.pipeline:
            f.normalize()

    def reset_state_variables(self) -> None:
        # language=rst
        """
        Contains resetting logic for the connection.
        """
        super().reset_state_variables()

        self._fold_cache = None
        self.out_w = None
        for f in self.pipeline:
            f.reset_state_variables()


class Conv1dConnection(AbstractConnection):
    # language=rst
    """
    Specifies one-dimensional convolutional synapses between one or two populations of neurons.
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
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.w = Parameter(self.w.to_sparse(), requires_grad=False)
