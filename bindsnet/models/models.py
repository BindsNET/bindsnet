from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.spatial.distance import euclidean
from torch import device
from torch.nn.modules.utils import _pair

from bindsnet.learning.MCC_learning import DiehlAndCook as MMCDiehlAndCook
from bindsnet.learning.MCC_learning import PostPre as MMCPostPre
from bindsnet.network import Network
from bindsnet.network.nodes import (
    ConductanceNodes,
    DiehlAndCookNodes,
    Input,
    LIFNodes,
)
from bindsnet.network.topology import (
    MCC_Connection,
    MCC_LocalConnection,
    MulticompartmentConnection,
)
from bindsnet.network.topology_features import Weight


class TwoLayerNetwork(Network):
    # language=rst
    """
    Implements an ``Input`` instance connected to a ``LIFNodes`` instance with a
    fully-connected ``MCC_Connection``.
    """

    def __init__(
        self,
        n_inpt: int,
        n_neurons: int = 100,
        dt: float = 1.0,
        wmin: float = 0.0,
        wmax: float = 1.0,
        nu: Optional[Union[float, Sequence[float]]] = (1e-4, 1e-2),
        reduction: Optional[callable] = None,
        norm: float = 78.4,
    ) -> None:
        # language=rst
        """
        Constructor for class ``TwoLayerNetwork``.

        :param n_inpt: Number of input neurons. Matches the 1D size of the input data.
        :param n_neurons: Number of neurons in the ``LIFNodes`` population.
        :param dt: Simulation time step.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param wmin: Minimum allowed weight on ``Input`` to ``LIFNodes`` synapses.
        :param wmax: Maximum allowed weight on ``Input`` to ``LIFNodes`` synapses.
        :param norm: ``Input`` to ``LIFNodes`` layer connection weights normalization
            constant.
        """
        super().__init__(dt=dt)

        self.n_inpt = n_inpt
        self.n_neurons = n_neurons
        self.dt = dt

        self.add_layer(Input(n=self.n_inpt, traces=True, tc_trace=20.0), name="X")
        self.add_layer(
            LIFNodes(
                n=self.n_neurons,
                traces=True,
                rest=-65.0,
                reset=-65.0,
                thresh=-52.0,
                refrac=5,
                tc_decay=100.0,
                tc_trace=20.0,
            ),
            name="Y",
        )

        w = 0.3 * torch.rand(self.n_inpt, self.n_neurons)
        self.add_connection(
            MCC_Connection(
                source=self.layers["X"],
                target=self.layers["Y"],
                w=w,
                update_rule=MMCPostPre,
                nu=nu,
                reduction=reduction,
                wmin=wmin,
                wmax=wmax,
                norm=norm,
            ),
            source="X",
            target="Y",
        )


class DiehlAndCook2015(Network):
    # language=rst
    """
    Implements the spiking neural network architecture from `(Diehl & Cook 2015)
    <https://www.frontiersin.org/articles/10.3389/fncom.2015.00099/full>`_.
    """

    def __init__(
        self,
        n_inpt: int,
        device: str = "cpu",
        batch_size: int = None,
        sparse: bool = False,
        n_neurons: int = 100,
        exc: float = 22.5,
        inh: float = 17.5,
        dt: float = 1.0,
        nu: Optional[Union[float, Sequence[float]]] = (1e-4, 1e-2),
        reduction: Optional[callable] = None,
        wmin: float = 0.0,
        wmax: float = 1.0,
        w_dtype: torch.dtype = torch.float32,
        norm: float = 78.4,
        theta_plus: float = 0.05,
        tc_theta_decay: float = 1e7,
        inpt_shape: Optional[Iterable[int]] = None,
        inh_thresh: float = -40.0,
        exc_thresh: float = -52.0,
        learning_rule: Optional[type] = None,
        learning_rule_kwargs: Optional[dict] = None,
        conductance: bool = False,
    ) -> None:
        # language=rst
        """
        Constructor for class ``DiehlAndCook2015``.

        :param n_inpt: Number of input neurons. Matches the 1D size of the input data.
        :param n_neurons: Number of excitatory, inhibitory neurons.
        :param exc: Strength of synapse weights from excitatory to inhibitory layer.
        :param inh: Strength of synapse weights from inhibitory to excitatory layer.
        :param dt: Simulation time step.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param wmin: Minimum allowed weight on input to excitatory synapses.
        :param wmax: Maximum allowed weight on input to excitatory synapses.
        :param w_dtype: Data type for :code:`w` tensor
        :param norm: Input to excitatory layer connection weights normalization
            constant.
        :param theta_plus: On-spike increment of ``DiehlAndCookNodes`` membrane
            threshold potential.
        :param tc_theta_decay: Time constant of ``DiehlAndCookNodes`` threshold
            potential decay.
        :param inpt_shape: The dimensionality of the input layer.
        :param learning_rule: ``bindsnet.learning.MCC_learning`` rule for the input to
            excitatory weights. Default ``PostPre`` (pair-based STDP, the rule the
            published BindsNET replication used). Pass
            ``bindsnet.learning.MCC_learning.DiehlAndCook`` for the paper's own
            post-spike-only rule; that also switches the input traces to the paper's
            accumulating form (``traces_additive=True``).
        :param learning_rule_kwargs: Extra options for the rule, e.g.
            ``{"x_tar": 0.4, "mu": 1.0}`` for ``DiehlAndCook``.
        :param conductance: Whether the synapses are conductances, as in the paper
            (``ConductanceNodes``), and do not add their weight to the voltage. The neurons
            then have the constants of the program of Diehl & Cook (2015).
        """
        super().__init__(dt=dt)

        self.n_inpt = n_inpt
        self.inpt_shape = inpt_shape
        self.n_neurons = n_neurons
        self.exc = exc
        self.inh = inh
        self.dt = dt

        if learning_rule is None:
            learning_rule = MMCPostPre
        learning_rule_kwargs = dict(learning_rule_kwargs or {})
        paper_rule = learning_rule is MMCDiehlAndCook

        # Layers
        input_layer = Input(
            n=self.n_inpt,
            shape=self.inpt_shape,
            traces=True,
            traces_additive=paper_rule,
            tc_trace=20.0,
        )
        exc_layer = (ConductanceNodes if conductance else DiehlAndCookNodes)(
            n=self.n_neurons,
            traces=True,
            rest=-65.0,
            reset=-65.0 if conductance else -60.0,
            thresh=exc_thresh,
            refrac=5,
            tc_decay=100.0,
            tc_trace=20.0,
            theta_plus=theta_plus,
            tc_theta_decay=tc_theta_decay,
        )
        inh_options = dict(
            n=self.n_neurons,
            traces=False,
            rest=-60.0,
            reset=-45.0,
            thresh=inh_thresh,
            tc_decay=10.0,
            refrac=2,
            tc_trace=20.0,
        )
        if conductance:
            inh_layer = ConductanceNodes(
                theta_plus=0.0, one_spike=False, e_inh=-85.0, **inh_options
            )
        else:
            inh_layer = LIFNodes(**inh_options)

        # Connections
        w = 0.3 * torch.rand(self.n_inpt, self.n_neurons)
        input_exc_conn = MulticompartmentConnection(
            source=input_layer,
            target=exc_layer,
            device=device,
            pipeline=[
                Weight(
                    "weight",
                    w,
                    value_dtype=w_dtype,
                    range=[wmin, wmax],
                    norm=norm,
                    reduction=reduction,
                    nu=nu,
                    learning_rule=learning_rule,
                    sparse=sparse,
                    **learning_rule_kwargs,
                )
            ],
        )
        w = self.exc * torch.diag(torch.ones(self.n_neurons))
        exc_inh_conn = MulticompartmentConnection(
            source=exc_layer,
            target=inh_layer,
            device=device,
            pipeline=[
                Weight(
                    "weight", w, value_dtype=w_dtype, range=[0, self.exc], sparse=sparse
                )
            ],
        )
        w = -self.inh * (
            torch.ones(self.n_neurons, self.n_neurons)
            - torch.diag(torch.ones(self.n_neurons))
        )
        inh_exc_conn = MulticompartmentConnection(
            source=inh_layer,
            target=exc_layer,
            device=device,
            pipeline=[
                Weight(
                    "weight",
                    w,
                    value_dtype=w_dtype,
                    range=[-self.inh, 0],
                    sparse=sparse,
                )
            ],
        )

        # Add to network
        self.add_layer(input_layer, name="X")
        self.add_layer(exc_layer, name="Ae")
        self.add_layer(inh_layer, name="Ai")
        self.add_connection(input_exc_conn, source="X", target="Ae")
        self.add_connection(exc_inh_conn, source="Ae", target="Ai")
        self.add_connection(inh_exc_conn, source="Ai", target="Ae")


class DiehlAndCook2015v2(Network):
    # language=rst
    """
    Slightly modifies the spiking neural network architecture from `(Diehl & Cook 2015)
    <https://www.frontiersin.org/articles/10.3389/fncom.2015.00099/full>`_ by removing
    the inhibitory layer and replacing it with a recurrent inhibitory connection in the
    output layer (what used to be the excitatory layer).
    """

    def __init__(
        self,
        n_inpt: int,
        n_neurons: int = 100,
        inh: float = 17.5,
        dt: float = 1.0,
        nu: Optional[Union[float, Sequence[float]]] = (1e-4, 1e-2),
        reduction: Optional[callable] = None,
        wmin: Optional[float] = 0.0,
        wmax: Optional[float] = 1.0,
        norm: float = 78.4,
        theta_plus: float = 0.05,
        tc_theta_decay: float = 1e7,
        inpt_shape: Optional[Iterable[int]] = None,
        exc_thresh: float = -52.0,
        learning_rule: Optional[type] = None,
        learning_rule_kwargs: Optional[dict] = None,
        conductance: bool = False,
    ) -> None:
        # language=rst
        """
        Constructor for class ``DiehlAndCook2015v2``.

        :param n_inpt: Number of input neurons. Matches the 1D size of the input data.
        :param n_neurons: Number of excitatory, inhibitory neurons.
        :param inh: Strength of synapse weights from inhibitory to excitatory layer.
        :param dt: Simulation time step.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param wmin: Minimum allowed weight on input to excitatory synapses.
        :param wmax: Maximum allowed weight on input to excitatory synapses.
        :param norm: Input to excitatory layer connection weights normalization
            constant.
        :param theta_plus: On-spike increment of ``DiehlAndCookNodes`` membrane
            threshold potential.
        :param tc_theta_decay: Time constant of ``DiehlAndCookNodes`` threshold
            potential decay.
        :param inpt_shape: The dimensionality of the input layer.
        :param learning_rule: ``bindsnet.learning.MCC_learning`` rule for the input
            weights. Default ``PostPre``. ``DiehlAndCook`` is the main rule of the paper; it
            also switches the input traces to the paper's accumulating form.
        :param learning_rule_kwargs: Extra options for the rule, e.g.
            ``{"x_tar": 0.4, "mu": 1.0}`` for ``DiehlAndCook``.
        :param conductance: Whether the synapses are conductances, as in the paper
            (``ConductanceNodes``), and do not add their weight to the voltage. The neurons
            then have the constants of the program of Diehl & Cook (2015).
        """
        super().__init__(dt=dt)

        if learning_rule is None:
            learning_rule = MMCPostPre
        paper_rule = learning_rule is MMCDiehlAndCook

        self.n_inpt = n_inpt
        self.inpt_shape = inpt_shape
        self.n_neurons = n_neurons
        self.inh = inh
        self.dt = dt

        input_layer = Input(
            n=self.n_inpt,
            shape=self.inpt_shape,
            traces=True,
            traces_additive=paper_rule,
            tc_trace=20.0,
        )
        self.add_layer(input_layer, name="X")

        output_layer = (ConductanceNodes if conductance else DiehlAndCookNodes)(
            n=self.n_neurons,
            traces=True,
            rest=-65.0,
            reset=-65.0 if conductance else -60.0,
            thresh=exc_thresh,
            refrac=5,
            tc_decay=100.0,
            tc_trace=20.0,
            theta_plus=theta_plus,
            tc_theta_decay=tc_theta_decay,
        )
        self.add_layer(output_layer, name="Y")

        w = 0.3 * torch.rand(self.n_inpt, self.n_neurons)
        input_connection = MCC_Connection(
            source=self.layers["X"],
            target=self.layers["Y"],
            w=w,
            update_rule=learning_rule,
            nu=nu,
            reduction=reduction,
            wmin=wmin,
            wmax=wmax,
            norm=norm,
            **(learning_rule_kwargs or {}),
        )
        self.add_connection(input_connection, source="X", target="Y")

        w = -self.inh * (
            torch.ones(self.n_neurons, self.n_neurons)
            - torch.diag(torch.ones(self.n_neurons))
        )
        recurrent_connection = MCC_Connection(
            source=self.layers["Y"],
            target=self.layers["Y"],
            w=w,
            wmin=-self.inh,
            wmax=0,
        )
        self.add_connection(recurrent_connection, source="Y", target="Y")


class IncreasingInhibitionNetwork(Network):
    # language=rst
    """
    Implements the inhibitory layer structure of the spiking neural network architecture
    from `(Hazan et al. 2018) <https://arxiv.org/abs/1807.09374>`_: the output neurons
    lie on a square lattice and inhibit each other in proportion to the square root of
    their distance, so that neighbors learn similar filters.

    The inhibition stays as it is built. The paper also lets it grow during the training
    (Sect. II.C); for that, change the weights of the connection from ``Y`` to ``Y``.
    """

    def __init__(
        self,
        n_input: int,
        n_neurons: int = 100,
        start_inhib: float = 0.0,
        max_inhib: float = -17.5,
        dt: float = 1.0,
        nu: Optional[Union[float, Sequence[float]]] = (1e-4, 1e-2),
        reduction: Optional[callable] = None,
        wmin: float = 0.0,
        wmax: float = 1.0,
        norm: float = 78.4,
        theta_plus: float = 0.05,
        tc_theta_decay: float = 1e7,
        inpt_shape: Optional[Iterable[int]] = None,
        exc_thresh: float = -52.0,
        learning_rule: Optional[type] = None,
        learning_rule_kwargs: Optional[dict] = None,
        conductance: bool = False,
    ) -> None:
        # language=rst
        """
        Constructor for class ``IncreasingInhibitionNetwork``.

        The weight between two output neurons at distance ``d`` is
        ``start_inhib + max_inhib * sqrt(d / d_max)``, where ``d_max`` is the largest
        distance on the lattice. Negative weights inhibit, positive ones excite.

        :param n_input: Number of input neurons. Matches the 1D size of the input data.
        :param n_neurons: Number of output neurons.
        :param start_inhib: Added to every weight between output neurons, also to that of
            a neuron to itself.
        :param max_inhib: What the distance adds to the weight of the farthest pair.
            Negative to inhibit; the default is the maximum of the paper's Fig. 3.
        :param dt: Simulation time step.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param wmin: Minimum allowed weight on input to excitatory synapses.
        :param wmax: Maximum allowed weight on input to excitatory synapses.
        :param norm: Input to excitatory layer connection weights normalization
            constant.
        :param theta_plus: On-spike increment of ``DiehlAndCookNodes`` membrane
            threshold potential.
        :param tc_theta_decay: Time constant of ``DiehlAndCookNodes`` threshold
            potential decay.
        :param inpt_shape: The dimensionality of the input layer.
        :param learning_rule: ``bindsnet.learning.MCC_learning`` rule for the input
            weights. Default ``PostPre``. ``WeightDependentPostPre`` is eq. (3) of
            `Hazan et al. (2019) <https://arxiv.org/abs/1906.11826>`_, where this
            architecture is described in more detail. ``DiehlAndCook`` also switches the
            input traces to the accumulating form.
        :param learning_rule_kwargs: Extra options for the rule, e.g.
            ``{"x_tar": 0.4, "mu": 1.0}`` for ``DiehlAndCook``.
        :param conductance: Whether the synapses are conductances, as in the paper
            (``ConductanceNodes``), and do not add their weight to the voltage. The neurons
            then have the constants of the program of Diehl & Cook (2015).
        """
        super().__init__(dt=dt)

        if learning_rule is None:
            learning_rule = MMCPostPre
        paper_rule = learning_rule is MMCDiehlAndCook

        self.n_input = n_input
        self.n_neurons = n_neurons
        self.n_sqrt = int(np.sqrt(n_neurons))
        self.start_inhib = start_inhib
        self.max_inhib = max_inhib
        self.dt = dt
        self.inpt_shape = inpt_shape

        input_layer = Input(
            n=self.n_input,
            shape=self.inpt_shape,
            traces=True,
            traces_additive=paper_rule,
            tc_trace=20.0,
        )
        self.add_layer(input_layer, name="X")

        output_layer = (ConductanceNodes if conductance else DiehlAndCookNodes)(
            n=self.n_neurons,
            traces=True,
            rest=-65.0,
            reset=-65.0 if conductance else -60.0,
            thresh=exc_thresh,
            refrac=5,
            tc_decay=100.0,
            tc_trace=20.0,
            theta_plus=theta_plus,
            tc_theta_decay=tc_theta_decay,
        )
        self.add_layer(output_layer, name="Y")

        w = 0.3 * torch.rand(self.n_input, self.n_neurons)
        input_output_conn = MCC_Connection(
            source=self.layers["X"],
            target=self.layers["Y"],
            w=w,
            update_rule=learning_rule,
            nu=nu,
            reduction=reduction,
            wmin=wmin,
            wmax=wmax,
            norm=norm,
            **(learning_rule_kwargs or {}),
        )
        self.add_connection(input_output_conn, source="X", target="Y")

        # add internal inhibitory connections
        w = torch.ones(self.n_neurons, self.n_neurons) - torch.diag(
            torch.ones(self.n_neurons)
        )
        for i in range(self.n_neurons):
            for j in range(self.n_neurons):
                if i != j:
                    x1, y1 = i // self.n_sqrt, i % self.n_sqrt
                    x2, y2 = j // self.n_sqrt, j % self.n_sqrt

                    w[i, j] = np.sqrt(euclidean([x1, y1], [x2, y2]))
        w = w / w.max()
        w = (w * self.max_inhib) + self.start_inhib
        recurrent_output_conn = MCC_Connection(
            source=self.layers["Y"], target=self.layers["Y"], w=w
        )
        self.add_connection(recurrent_output_conn, source="Y", target="Y")


class LocallyConnectedNetwork(Network):
    # language=rst
    """
    Defines a two-layer network in which the input layer is "locally connected" to the
    output layer, and the output layer is recurrently inhibited connected such that
    neurons with the same input receptive field inhibit each other. This is the
    architecture of `(Saunders et al. 2019) <https://arxiv.org/abs/1904.06269>`_, with the
    neuron constants of its Sect. 3.1.
    """

    def __init__(
        self,
        n_inpt: int,
        input_shape: List[int],
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]],
        n_filters: int,
        inh: float = 25.0,
        dt: float = 1.0,
        nu: Optional[Union[float, Sequence[float]]] = (1e-4, 1e-2),
        reduction: Optional[callable] = None,
        theta_plus: float = 0.05,
        tc_theta_decay: float = 1e6,
        wmin: float = 0.0,
        wmax: float = 1.0,
        norm: Optional[float] = 0.2,
        exc_thresh: float = -52.0,
        tc_decay: float = 20.0,
        reset: float = -65.0,
        one_spike_per_field: bool = True,
    ) -> None:
        # language=rst
        """
        Constructor for class ``LocallyConnectedNetwork``. Uses ``DiehlAndCookNodes`` to
        avoid multiple spikes per timestep among the neurons of one receptive field.

        :param n_inpt: Number of input neurons. Matches the 1D size of the input data.
        :param input_shape: Two-dimensional shape of input population.
        :param kernel_size: Size of input windows. Integer or two-tuple of integers.
        :param stride: Length of vertical, horizontal stride across input space. Integer
            or two-tuple of integers.
        :param n_filters: Number of locally connected filters per input region. Integer
            or two-tuple of integers.
        :param inh: Strength of synapse weights from output layer back onto itself.
        :param dt: Simulation time step.
        :param nu: Single or pair of learning rates for pre- and post-synaptic events,
            respectively.
        :param reduction: Method for reducing parameter updates along the minibatch
            dimension.
        :param wmin: Minimum allowed weight on ``Input`` to ``DiehlAndCookNodes``
            synapses.
        :param wmax: Maximum allowed weight on ``Input`` to ``DiehlAndCookNodes``
            synapses.
        :param theta_plus: On-spike increment of ``DiehlAndCookNodes`` membrane
            threshold potential.
        :param tc_theta_decay: Time constant of ``DiehlAndCookNodes`` threshold
            potential decay.
        :param norm: Mean weight of a neuron's ``Input`` to ``DiehlAndCookNodes``
            synapses after normalization. The paper's constant is their sum: ``norm``
            times the number of inputs in the receptive field.
        :param exc_thresh: Threshold voltage of the output neurons, before adaptation.
        :param tc_decay: Time constant of the voltage of the output neurons.
        :param reset: Voltage of an output neuron after its spike.
        :param one_spike_per_field: Whether one neuron of each receptive field may spike
            per timestep. If ``False``, one neuron of the whole layer.
        """
        super().__init__(dt=dt)

        kernel_size = _pair(kernel_size)
        stride = _pair(stride)

        self.n_inpt = n_inpt
        self.input_shape = input_shape
        self.kernel_size = kernel_size
        self.stride = stride
        self.n_filters = n_filters
        self.inh = inh
        self.dt = dt
        self.theta_plus = theta_plus
        self.tc_theta_decay = tc_theta_decay
        self.wmin = wmin
        self.wmax = wmax
        self.norm = norm

        if kernel_size == input_shape:
            conv_size = [1, 1]
        else:
            conv_size = (
                int((input_shape[0] - kernel_size[0]) / stride[0]) + 1,
                int((input_shape[1] - kernel_size[1]) / stride[1]) + 1,
            )

        input_layer = Input(n=self.n_inpt, traces=True, tc_trace=20.0)

        output_layer = DiehlAndCookNodes(
            n=self.n_filters * conv_size[0] * conv_size[1],
            traces=True,
            rest=-65.0,
            reset=reset,
            thresh=exc_thresh,
            refrac=5,
            tc_decay=tc_decay,
            tc_trace=20.0,
            theta_plus=theta_plus,
            tc_theta_decay=tc_theta_decay,
            one_spike_groups=(
                conv_size[0] * conv_size[1] if one_spike_per_field else 1
            ),
        )
        input_output_conn = MCC_LocalConnection(
            input_layer,
            output_layer,
            kernel_size=kernel_size,
            stride=stride,
            n_filters=n_filters,
            nu=nu,
            reduction=reduction,
            update_rule=MMCPostPre,
            wmin=wmin,
            wmax=wmax,
            norm=norm,
            input_shape=input_shape,
        )

        w = torch.zeros(n_filters, *conv_size, n_filters, *conv_size)
        for fltr1 in range(n_filters):
            for fltr2 in range(n_filters):
                if fltr1 != fltr2:
                    for i in range(conv_size[0]):
                        for j in range(conv_size[1]):
                            w[fltr1, i, j, fltr2, i, j] = -inh

        w = w.view(
            n_filters * conv_size[0] * conv_size[1],
            n_filters * conv_size[0] * conv_size[1],
        )
        recurrent_conn = MCC_Connection(output_layer, output_layer, w=w)

        self.add_layer(input_layer, name="X")
        self.add_layer(output_layer, name="Y")
        self.add_connection(input_output_conn, source="X", target="Y")
        self.add_connection(recurrent_conn, source="Y", target="Y")
