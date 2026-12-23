from bindsnet.encoding import encodings


class Encoder:
    # language=rst
    """
    Base class for spike encodings transforms.

    Calls ``self.enc`` from the subclass and passes whatever arguments were provided.
    ``self.enc`` must be callable with ``torch.Tensor``, ``*args``, ``**kwargs``
    """

    def __init__(self, *args, **kwargs) -> None:
        self.enc_args = args
        self.enc_kwargs = kwargs

    def __call__(self, img):
        return self.enc(img, *self.enc_args, **self.enc_kwargs)


class NullEncoder(Encoder):
    # language=rst
    """
    Pass through of the datum that was input.

    .. note::
        This is not a real spike encoder. Be careful with the usage of this class.
    """

    def __init__(self):
        super().__init__()

    def __call__(self, img):
        return img


class SingleEncoder(Encoder):
    def __init__(self, time: int, dt: float = 1.0, sparsity: float = 0.5, **kwargs):
        # language=rst
        """
        Creates a callable SingleEncoder which encodes as defined in
        ``bindsnet.encoding.single``

        :param time: Length of single spike train per input variable.
        :param dt: Simulation time step.
        :param sparsity: Sparsity of the input representation. 0 for no spikes and 1 for
            all spikes.

        Keyword arguments:

        :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
            ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
            default becomes ``torch.bool`` in 0.4.0.
        """
        super().__init__(time, dt=dt, sparsity=sparsity, **kwargs)

        self.enc = encodings.single


class RepeatEncoder(Encoder):
    def __init__(self, time: int, dt: float = 1.0, **kwargs):
        # language=rst
        """
        Creates a callable ``RepeatEncoder`` which encodes as defined in
        ``bindsnet.encoding.repeat``

        :param time: Length of repeat spike train per input variable.
        :param dt: Simulation time step.
        """
        super().__init__(time, dt=dt, **kwargs)

        self.enc = encodings.repeat


class BernoulliEncoder(Encoder):
    def __init__(self, time: int, dt: float = 1.0, **kwargs):
        # language=rst
        """
        Creates a callable ``BernoulliEncoder`` which encodes as defined in
        :code:`bindsnet.encoding.bernoulli`

        :param time: Length of Bernoulli spike train per input variable.
        :param dt: Simulation time step.

        Keyword arguments:

        :param float max_prob: Maximum probability of spike per time step.
        :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
            ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
            default becomes ``torch.bool`` in 0.4.0.
        """
        super().__init__(time, dt=dt, **kwargs)

        self.enc = encodings.bernoulli


class PoissonEncoder(Encoder):
    def __init__(
        self,
        time: int,
        dt: float = 1.0,
        approx: bool = False,
        true_poisson: bool = False,
        **kwargs,
    ):
        # language=rst
        """
        Creates a callable PoissonEncoder which encodes as defined in
        ``bindsnet.encoding.poisson``. By default the trains are more regular than a
        Poisson process; see there.

        :param time: Length of the spike train per input variable.
        :param dt: Simulation time step.
        :param approx: Bool: use alternate faster, less accurate computation.
        :param true_poisson: Draw a Poisson process instead.

        Keyword arguments:

        :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
            ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
            default becomes ``torch.bool`` in 0.4.0.
        """
        super().__init__(
            time, dt=dt, approx=approx, true_poisson=true_poisson, **kwargs
        )

        self.enc = encodings.poisson


class RankOrderEncoder(Encoder):
    def __init__(self, time: int, dt: float = 1.0, **kwargs):
        # language=rst
        """
        Creates a callable RankOrderEncoder which encodes as defined in
        :code:`bindsnet.encoding.rank_order`

        :param time: Length of RankOrder spike train per input variable.
        :param dt: Simulation time step.

        Keyword arguments:

        :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
            ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
            default becomes ``torch.bool`` in 0.4.0.
        """
        super().__init__(time, dt=dt, **kwargs)

        self.enc = encodings.rank_order
