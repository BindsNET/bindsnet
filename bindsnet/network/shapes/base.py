import warnings
from abc import ABC, abstractmethod
from math import prod
from typing import Optional, Tuple

import numpy as np
import torch

# The two default batch reductions (batch size 1, and above). Both are a sum.
DEFAULT_REDUCTIONS = (torch.squeeze, torch.sum)


def reduce_batch(reduction: callable, x: torch.Tensor) -> torch.Tensor:
    # language=rst
    """
    Reduce per-sample updates ``x`` (``[batch, ...]``) over the batch. The default
    ``torch.squeeze`` (chosen for batch size 1) means a sum over a larger batch; for one
    sample both are exact.
    """
    if reduction not in DEFAULT_REDUCTIONS:
        try:
            return reduction(x, dim=0)
        except TypeError as e:
            raise TypeError(
                "a reduction is called as reduction(x, dim=0); dimension 0 is the batch"
            ) from e
    return x[0] if len(x) == 1 else x.sum(0)


def one_per_sample(reward, n_dims: int) -> bool:
    # language=rst
    """
    Whether ``reward`` holds one number per sample, ``[batch, 1, ...]`` with ``n_dims``
    ones, and not one per neuron or per weight.
    """
    return (
        isinstance(reward, torch.Tensor)
        and reward.dim() == n_dims + 1
        and reward.numel() == len(reward)
    )


def _read_tensor(name: str, value, **options) -> torch.Tensor:
    # language=rst
    """
    ``torch.as_tensor`` with an error that names the argument.
    """
    try:
        return torch.as_tensor(value, **options)
    except (TypeError, ValueError, RuntimeError) as e:
        raise TypeError(f"{name} takes a number or a tensor, not {value!r:.60}") from e


class _BuildOption(property):
    """
    An option that is read once, when a connection is built. Setting it later warns, and
    says what to do instead. ``depth`` is that of the caller, for the warning.
    """

    def __init__(self, name: str, is_built, remedy: str, depth: int) -> None:
        def get(owner):
            if name in vars(owner):
                return vars(owner)[name]
            raise AttributeError(
                f"{type(owner).__name__!r} object has no attribute {name!r}"
            )

        def put(owner, value):
            if is_built(owner):
                warnings.warn(
                    f"{type(owner).__name__}: {name} was read when the connection was "
                    f"built, and setting it now has no effect: {remedy}",
                    stacklevel=depth,
                )
            vars(owner)[name] = value

        super().__init__(get, put, lambda owner: vars(owner).pop(name))


def _check_fit(name: str, x, shape: tuple) -> None:
    # language=rst
    """
    Raise if ``x``, one of the limits of a weight, is not a number and does not broadcast
    to ``shape``, that of the weights.
    """
    form = tuple(getattr(x, "shape", ()))
    if len(form) > len(shape) or any(
        a not in (1, b) for a, b in zip(form[::-1], tuple(shape)[::-1])
    ):
        raise ValueError(
            f"{name} of shape {form} does not fit weights of shape {tuple(shape)}"
        )


def change_count(x) -> Optional[int]:
    # language=rst
    """
    How often torch saw ``x`` change in place. None for what is not a tensor, and for a
    tensor that was made in inference mode: torch does not count its changes, also after
    a move.
    """
    if not isinstance(x, torch.Tensor):
        return None
    try:
        return x._version
    except RuntimeError:
        return None


def unchanged(x, kept, count) -> bool:
    # language=rst
    """
    Whether ``x``, a number or a tensor, is still the object ``kept``, with the
    :func:`change_count` it had then. False if torch does not count its changes.
    """
    if x is not kept or not isinstance(x, torch.Tensor):
        return x is kept
    return count is not None and change_count(x) == count


def spread(x: torch.Tensor, shape: tuple) -> torch.Tensor:
    # language=rst
    """
    ``x`` in the form of the weights, with a batch dimension in front if it has one.
    """
    if x.shape == shape:
        return x
    batch = x.shape[: max(x.dim() - len(shape), 0)]
    return x if x.shape == batch + shape else x.expand(*batch, *shape)


def mean_per_sample(s: torch.Tensor, n_dims: int = 1) -> torch.Tensor:
    # language=rst
    """
    Mean activity of each sample, ``[batch, 1, ...]`` with ``n_dims`` ones.
    """
    mean = s.float().flatten(1).mean(1, keepdim=True)
    return mean if n_dims == 1 else mean.view(-1, *[1] * n_dims)


class Topology(ABC):
    # language=rst
    """
    The shape of a ``MulticompartmentConnection``: the form of its weights, how spikes
    cross them, and the correlation between its two sides. Learning rules and features
    ask the shape, so a new shape works with all of them, except two that need ``Dense``:
    values stored sparse, and the adaptation features.

    A subclass sets :attr:`param_shape` in :meth:`bind` and defines :meth:`apply`,
    :meth:`corr`, :meth:`abs_sum` and :meth:`source_positive`. The other methods follow
    from these; a shape overrides them for speed, or to keep the last bits of an older
    formula.
    """

    # Shape of a feature value; None for a shape without weights.
    param_shape: Optional[Tuple[int, ...]] = None
    # Shape of an offset given once per target (per output channel of a convolution).
    bias_shape: Tuple[int, ...] = ()
    # False: a rule may sum the batch before it keeps a trace of the correlation.
    keeps_samples = True
    # True: :meth:`corr_sum` over the default reductions writes into ``out``.
    fills_out = False
    # False: the shape has no correlation, so no learning rule works on it.
    learns = True
    # Names of the tensors, ``[batch, ...]``, that are saved, moved and reset with the
    # connection. They exist from :meth:`bind` on.
    state: Tuple[str, ...] = ()
    # Set when a connection takes the shape; a shape belongs to one connection.
    connected = False

    source = target = None  # the layers, set by bind()

    def bind(self, source, target) -> None:
        # language=rst
        """
        Tie the shape to its two layers. A subclass checks their sizes here and sets
        ``param_shape`` and ``bias_shape``.
        """
        self.source, self.target = source, target

    # Bytes. The memory of a smaller matrix never goes back to the system (glibc: 128 KiB).
    _large_from = 2**17
    _kept = None  # see _memory
    _reads = None  # the source neurons that the kernels read, if the shape has asked

    def __getstate__(self) -> dict:
        # Neither a file nor a copy needs what is made again when it is missing.
        return {k: v for k, v in vars(self).items() if k not in ("_kept", "_reads")}

    def _memory(self, name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
        # Room on the CPU for a result of samples times weights, the same at every step.
        # The system may take a large matrix back as soon as it is freed, and then fills a
        # new one with fresh pages at every step. No result
        # that a caller gets may lie here.
        self._kept = {} if self._kept is None else self._kept
        kept = self._kept.get(name)
        if kept is None or kept.shape != shape or kept.dtype != dtype:
            with torch.inference_mode(False):  # it may outlive that mode
                kept = torch.empty(tuple(shape), dtype=dtype, device="cpu")
            self._kept[name] = kept
        return kept

    def _corr_into(self, out, pre, post, stored) -> torch.Tensor:
        # ``corr(pre, post, stored)`` in the memory of ``out``, with the same bits.
        raise NotImplementedError

    # Whether the shape has ``_corr_into``.
    _writes_corr = False

    def _large_corr(self, pre, post, stored) -> Optional[tuple]:
        # The size of ``corr(pre, post, stored)`` if kept memory helps, else None.
        if not (self._writes_corr and pre.is_cpu and pre.dtype == post.dtype):
            return None
        size = (len(pre), *(self.param_shape if stored is None else stored[0].shape))
        if prod(size) * pre.element_size() < self._large_from or len(pre) != len(post):
            return None  # ``corr`` refuses sides that differ in their number of samples
        if torch.is_grad_enabled() and (pre.requires_grad or post.requires_grad):
            return None  # autograd needs the results it saw
        return size

    ### What a shape gives ###

    @abstractmethod
    def apply(
        self, s: torch.Tensor, a: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # language=rst
        """
        Carry spikes through the weights.

        :param s: Spikes, ``[batch, *source.shape]``.
        :param a: Effective weights, ``param_shape``, or ``[batch, *param_shape]`` for one
            set per sample.
        :param bias: Offset per target, ``bias_shape``.
        :return: Input to the target layer, ``[batch, *target.shape]``.
        """

    @abstractmethod
    def corr(self, pre: torch.Tensor, post: torch.Tensor, stored=None) -> torch.Tensor:
        # language=rst
        """
        Correlation of the two sides at every weight, one per sample: the gradient of
        ``(apply(pre, a) * post).sum()`` in ``a``. Every learning rule is built on it.

        :param pre: Source activity in this shape's :meth:`layout`.
        :param post: Target activity in the same layout.
        :param stored: For a sparse value, the ``(row, column)`` index lists of its
            stored entries; the result then holds only these.
        :return: ``[batch, *param_shape]``, or ``[batch, stored]``.
        """

    @abstractmethod
    def abs_sum(self, w: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Sum of ``|w|`` over each group of weights that ``norm`` normalizes together,
        in a shape that broadcasts to ``w``.
        """

    @abstractmethod
    def source_positive(self, w: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Whether the source neuron of each weight is excitatory: the weights that leave
        it sum to 0 or more. A bool tensor that broadcasts to ``w``.
        """

    ### What a shape may change, for speed or for the last bit ###

    def add_to_trace_(self, trace, decay: float, pre, post, stored=None) -> None:
        # language=rst
        """
        ``trace = decay * trace + corr(pre, post)``, one per sample, in place.

        :param trace: ``[batch, *param_shape]``, or ``[batch, stored]``.
        """
        size = self._large_corr(pre, post, stored)
        if size is None:
            change = self.corr(pre, post, stored)  # first: it may refuse its arguments
        else:
            room = self._memory("corr", size, pre.dtype)
            change = self._corr_into(room, pre, post, stored)
        trace.mul_(decay).add_(change)

    def layout(self, x: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        Layer activity (``[batch, *layer.shape]``) in the form :meth:`corr` takes.
        """
        return x.float()

    def offset(self, b: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        What an additive value per weight gives each target: the sum over the synapses
        that reach it, whether or not they carried a spike.

        :param b: ``param_shape``, or what broadcasts to it, with a batch dimension in
            front if it differs per sample.
        :return: ``target.shape``, or ``[1 or batch, *target.shape]``.
        """
        b = spread(b, self.param_shape)
        n = b.size(0) if b.dim() > len(self.param_shape) else 1
        ones = torch.ones(n, *self.source.shape, device=b.device, dtype=b.dtype)
        return self.apply(ones, b)

    def in_target_form(self, x: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        ``[..., target.n]`` as ``[..., *target.shape]``.
        """
        shape = self.target.shape
        return x if len(shape) == 1 else x.view(*x.shape[:-1], *shape)

    def corr_sum(self, pre, post, reduction, stored=None, out=None) -> torch.Tensor:
        # language=rst
        """
        :meth:`corr`, reduced over the batch.

        :param out: Memory of the form of the result. Only a shape with
            ``fills_out = True`` writes into it, and only for all pairs of neurons
            (``stored`` is None) and the default reductions. Others ignore it.
        """
        return reduce_batch(reduction, self.corr(pre, post, stored))

    def add_corr_(self, w, pre, post, rate, sign, reduction, stored=None) -> None:
        # language=rst
        """
        ``w += sign * rate * corr(pre, post)``, reduced over the batch, in place.
        """
        w.add_(rate * self.corr_sum(pre, post, reduction, stored), alpha=sign)

    def eligibility(
        self, p_plus, s_post, s_pre, p_minus, per_sample, stored=None, out=None
    ) -> torch.Tensor:
        # language=rst
        """
        Point eligibility of the reward rules, ``P+ s_post + s_pre P-`` at every weight.

        :param per_sample: False allows a shape with ``keeps_samples = False`` to return
            the sum over the batch, ``[1, *param_shape]``.
        :param out: The result of an earlier call, whose memory the shape may use again.
        """
        size, dtype = self._large_corr(p_plus, s_post, stored), p_plus.dtype
        if (
            size is None
            or self._large_corr(s_pre, p_minus, stored) != size
            or s_pre.dtype != dtype
        ):
            e = self.corr(p_plus, s_post, stored)
            return e.add_(self.corr(s_pre, p_minus, stored))
        if out is None or out.shape != size or out.dtype != dtype or not out.is_cpu:
            out = p_plus.new_empty(size)
        self._corr_into(out, p_plus, s_post, stored)
        room = self._memory("corr", size, dtype)
        return out.add_(self._corr_into(room, s_pre, p_minus, stored))

    def rewarded_sum(self, past, reward, reduction, stored=None) -> torch.Tensor:
        # language=rst
        """
        ``reward * eligibility``, reduced over the batch, as a tensor of its own.

        :param past: ``(P+, s_post, s_pre, P-)``, as :meth:`eligibility` takes them.
        """
        # The batch is summed at the end, so what is returned does not lie in ``out``.
        size, out = self._large_corr(*past[:2], stored), None
        if size is not None and len(past[0]) > 1 and reduction in DEFAULT_REDUCTIONS:
            out = self._memory("eligibility", size, past[0].dtype)
        e = self.eligibility(*past, per_sample=True, stored=stored, out=out)
        if isinstance(reward, torch.Tensor) and reward.dim():
            if e is not out or torch.promote_types(e.dtype, reward.dtype) != e.dtype:
                return reduce_batch(reduction, reward * e)
        return reduce_batch(reduction, e.mul_(reward))

    def rewarded(self, rate, reward, e: torch.Tensor) -> torch.Tensor:
        # language=rst
        """
        ``rate * reward * e``, for rules that keep a trace of the eligibility. The order
        of the products decides the last bit.

        :param reward: A number, one per sample, ``[batch, 1, ...]``, or a tensor that
            broadcasts to ``e``.
        """
        return rate * reward * e

    def add_rewarded_(self, w, past, rate, reward, reduction, stored=None) -> None:
        # language=rst
        """
        ``w += rate * reward * eligibility``, reduced over the batch, in place.

        :param past: ``(P+, s_post, s_pre, P-)``, as :meth:`eligibility` takes them.
        """
        w.add_(self.rewarded_sum(past, reward, reduction, stored).mul_(rate))


# Arguments of a ``Weight``, and their names in ``from_old_arguments``.
_NAMES_OF_WEIGHT = {
    "learning_rule": "update_rule",
    "value": "w",
    "value_dtype": "w_dtype",
    "range": "wmin and wmax",
    "enforce_polarity": "Dales_rule",
}


def from_old_arguments(
    source,
    target,
    topology: Topology,
    nu,
    reduction,
    weight_decay,
    w_dtype,
    *,
    w: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    wmin=-torch.inf,
    wmax=torch.inf,
    norm: Optional[float] = None,
    update_rule: Optional[type] = None,
    Dales_rule: Optional[torch.Tensor] = None,
    decay: Optional[float] = None,
    sparse: bool = False,
    device=None,
    manual_update: bool = False,
    traces: bool = False,
    **rule_options,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` built from the arguments of the connection
    classes that came before it, on any shape. The ``MCC_`` functions call it. Their
    connections keep three habits of those classes: ``update()`` called by hand learns
    unless told not to, ``NetworkMonitor`` records ``w`` by default, and a CSRM target
    gets its window of past spikes through the current weights.

    :param topology: The shape of the connection.
    :param w: Strengths of synapses; by default drawn between ``wmin`` and ``wmax``.
    :param b: Target population bias, one per target neuron (per output channel of a
        convolution).
    :param wmin: Minimum allowed value(s) on the connection weights. Single value, or
        tensor of same size as w
    :param wmax: Maximum allowed value(s) on the connection weights. Single value, or
        tensor of same size as w
    :param norm: Sum of the absolute weights that ``normalize`` restores, per target
        neuron (or per kernel).
    :param update_rule: Learning rule. A rule of ``bindsnet.learning`` is replaced by its
        multicompartment version.
    :param Dales_rule: Boolean tensor in the form of the weights where True means force
        zero or positive values and False means force zero or negative values.
    :param decay: Has no effect on weights, as before; ``weight_decay`` is the one that
        shrinks them.
    :param sparse: Store only the weights that are not 0.
    :param device: Device of the weights; by default that of ``w``.
    :param manual_update: Set to :code:`True` to learn only when a feature's ``update`` is
        called by hand.
    :param traces: Set to :code:`True` to record the connection's activity.
    :param rule_options: Options of the learning rule, such as ``tc_plus``.
    """
    from bindsnet.network.nodes import Nodes
    from bindsnet.network.topology import MulticompartmentConnection
    from bindsnet.network.topology_features import Bias, Weight

    assert isinstance(source, Nodes), "Source is not a Nodes object"
    assert isinstance(target, Nodes), "Target is not a Nodes object"
    for theirs, ours in _NAMES_OF_WEIGHT.items():
        if theirs in rule_options:
            raise TypeError(
                f"{theirs} is an argument of a Weight feature; here its name is {ours}"
            )
    if decay is not None:
        warnings.warn(
            "decay has no effect on the weights; use weight_decay", stacklevel=3
        )
    if device is None:
        device = w.device if isinstance(w, torch.Tensor) else "cpu"
    topology.bind(source, target)
    if b is not None:
        b = _read_tensor("b", b)
        if b.shape != topology.bias_shape:
            try:  # one number for all targets, or one row of them
                b = b.expand(1, *topology.bias_shape)[0].clone()
            except RuntimeError as e:
                raise ValueError(
                    f"b of shape {tuple(b.shape)} does not give one number per target, "
                    f"{topology.bias_shape}"
                ) from e
    # numpy's numbers and arrays, and a tensor with the two rates
    if isinstance(nu, (np.generic, np.ndarray, torch.Tensor)):
        nu = nu.tolist()
    if isinstance(norm, (np.generic, np.ndarray)):
        norm = norm.item() if norm.size == 1 else torch.as_tensor(norm)
    low, high = (
        _read_tensor(name, v, dtype=torch.float32, device=device)
        for name, v in (("wmin", wmin), ("wmax", wmax))
    )
    for name, r in (("wmin", low), ("wmax", high)):
        _check_fit(name, r, topology.param_shape)
    bounded = bool((low != -torch.inf).any() or (high != torch.inf).any())
    if w is None:
        draw = torch.rand(topology.param_shape, device="cpu").to(device)
        if (low == -torch.inf).any() or (high == torch.inf).any():
            w = torch.clamp(draw, low, high)
        else:
            w = low + draw * (high - low)
        w = w.to(w_dtype)
    else:
        w = _read_tensor("w", w, device=device)
        w = w.to_dense() if w.is_sparse else w
        if w.numel() != 1 and w.dim() < len(topology.param_shape):
            raise ValueError(
                f"w of shape {tuple(w.shape)}: this connection needs "
                f"{tuple(topology.param_shape)}"
            )
        if bounded:
            given, w = w, torch.clamp(w, low, high)
            if sparse and ((given == 0) & (w != 0)).any():
                warnings.warn(
                    "wmin above 0, or wmax below 0, fills in the synapses that w lacks: "
                    "they are stored and learn too. SparseConnection does the same",
                    stacklevel=3,
                )
    weight = Weight(
        "w",
        w,
        value_dtype=w_dtype,
        range=[r.item() if r.numel() == 1 else r for r in (low, high)],
        norm=norm,
        learning_rule=update_rule,
        nu=(
            (0.0, 0.0)
            if nu is None
            else [nu] * 2 if isinstance(nu, (float, int)) else nu
        ),
        reduction=reduction,
        decay=float(weight_decay or 0.0),
        enforce_polarity=(
            False
            if Dales_rule is None
            else _read_tensor("Dales_rule", Dales_rule, dtype=torch.bool)
        ),
        sparse=sparse,
        **rule_options,
    )
    pipeline = [weight] if b is None else [weight, Bias("b", b, value_dtype=b.dtype)]
    connection = MulticompartmentConnection(
        source,
        target,
        device,
        pipeline,
        manual_update=manual_update,
        traces=traces,
        topology=topology,
    )
    connection._old_habits = True
    return connection
