import functools
import tempfile
import warnings
from numbers import Number
from typing import Dict, Iterable, Optional, Sequence, Type, Union

import torch

from bindsnet._deprecation import REMOVED, announce, warn_of_old_file
from bindsnet.encoding.streams import Stream
from bindsnet.learning.reward import AbstractReward
from bindsnet.network.monitors import AbstractMonitor
from bindsnet.network.nodes import AbstractInput, CSRMNodes, Input, Nodes, _by_sign
from bindsnet.network.shapes.base import change_count
from bindsnet.network.topology import (
    AbstractConnection,
    AbstractMulticompartmentConnection,
    MulticompartmentConnection,
)
from bindsnet.utils import time_steps


def _tidy_when_stopped(run):
    """
    ``run`` of a network, which leaves nothing half done when Ctrl-C or an error stops it:
    the next run then starts as after one that ended.
    """

    @functools.wraps(run)
    def tidy(self, *args, **kwargs):
        try:
            return run(self, *args, **kwargs)
        except BaseException as stop:
            self._after_a_stop(stop)
            raise

    return tidy


def _outside_inference_mode(method):
    """
    ``method`` of a network, done outside ``torch.inference_mode()`` when it is called in it:
    what a network keeps from one run to the next may not be made there, because nothing can
    write into it afterwards. A network that was itself made in that mode stays in it.
    """

    @functools.wraps(method)
    def outside(self, *args, **kwargs):
        if torch.is_inference_mode_enabled() and not self._made_in_inference_mode():
            with torch.inference_mode(False), torch.no_grad():
                return method(self, *args, **kwargs)
        return method(self, *args, **kwargs)

    return outside


def load(
    file_name: str,
    map_location: str = "cpu",
    learning: bool = None,
    weights_only: bool = False,
) -> "Network":
    # language=rst
    """
    Loads serialized network object from disk.

    .. warning::
        **Only load network files you created yourself or otherwise trust.**

        Network files are Python pickle files. Loading one runs code that is
        stored inside it, so a file from an untrusted source (a download, a
        model-sharing site, shared group storage, a file sent by someone else)
        can run arbitrary commands on your machine as soon as you call this
        function. There is no way to inspect a pickle file safely before
        loading it.

        This is the standard behaviour of :func:`torch.load` and applies to
        saved models across the PyTorch ecosystem, not just to BindsNET.

        ``weights_only=True`` asks PyTorch to refuse to execute code while
        loading, but it **cannot** load networks written by
        :py:meth:`Network.save`, because those store the whole network object
        rather than a plain tensor state dictionary. It is offered here only
        for files you know contain plain tensors.

    :param file_name: Path to serialized network object on disk.
    :param map_location: One of ``"cpu"`` or ``"cuda"``. Defaults to ``"cpu"``.
    :param learning: Whether to load with learning enabled, in the connections and in
        the layers, as ``Network.train`` sets it. Default loads value from disk.
    :param weights_only: Passed through to :func:`torch.load`. Defaults to
        ``False``, which permits code execution and is required to load files
        written by :py:meth:`Network.save`. Set to ``True`` to refuse code
        execution, which only works for files holding plain tensors.
    """
    network = torch.load(
        open(file_name, "rb"), map_location=map_location, weights_only=weights_only
    )
    if learning is not None and "learning" in vars(network):
        network.train(learning)  # its layers too, whose thresholds may adapt
    warn_of_old_file(file_name, network)

    return network


# Options of ``Network.run`` that are given by name, and what the names stand for.
_NAMED_IN_RUN = {
    **dict.fromkeys(("inputs", "clamp", "unclamp", "injects_v"), "layer"),
    **dict.fromkeys(("masks", "a_plus", "a_minus"), "connection"),
}


def _signals(connection) -> list:
    # The layers that its learning rules read besides the source and the target.
    rules = (
        getattr(f, "learning_rule", None) for f in getattr(connection, "pipeline", ())
    )
    return [r._signal for r in rules if getattr(r, "_signal", None) is not None]


def _signs(w) -> Optional[set]:
    # Which of 1 and -1 are among the signs of the numbers in ``w``; None if it has none.
    if not isinstance(w, torch.Tensor) or w.dtype is torch.bool:
        return None
    w = w.coalesce().values() if w.is_sparse else w
    if not w.numel():
        return None
    return {x for x, some in ((1, w.max() > 0), (-1, w.min() < 0)) if some}


# What a neuron carries from step to step besides its spike, as far as a layer has it.
_STATE = ("v", "i", "g_exc", "g_inh", "refrac_count")


class Network(torch.nn.Module):
    # language=rst
    """
    Central object of the ``bindsnet`` package. Responsible for the simulation and
    interaction of nodes and connections.

    **Example:**

    .. code-block:: python

        import torch
        import matplotlib.pyplot as plt

        from bindsnet         import encoding
        from bindsnet.network import Network, nodes, topology, monitors

        network = Network(dt=1.0)  # Instantiates network.

        X = nodes.Input(100)  # Input layer.
        Y = nodes.LIFNodes(100)  # Layer of LIF neurons.
        C = topology.MCC_Connection(source=X, target=Y, w=torch.rand(X.n, Y.n))  # Connection from X to Y.

        # Spike monitor objects.
        M1 = monitors.Monitor(obj=X, state_vars=['s'])
        M2 = monitors.Monitor(obj=Y, state_vars=['s'])

        # Add everything to the network object.
        network.add_layer(layer=X, name='X')
        network.add_layer(layer=Y, name='Y')
        network.add_connection(connection=C, source='X', target='Y')
        network.add_monitor(monitor=M1, name='X')
        network.add_monitor(monitor=M2, name='Y')

        # Create Poisson-distributed spike train inputs.
        data = 15 * torch.rand(100)  # Generate random Poisson rates for 100 input neurons.
        train = encoding.poisson(datum=data, time=5000, spike_dtype=torch.bool)  # Encode input as 5000ms Poisson spike trains.

        # Simulate network on generated spike trains.
        inputs = {'X' : train}  # Create inputs mapping.
        network.run(inputs=inputs, time=5000)  # Run network simulation.

        # Plot spikes of input and output layers.
        spikes = {'X' : M1.get('s'), 'Y' : M2.get('s')}

        fig, axes = plt.subplots(2, 1, figsize=(12, 7))
        for i, layer in enumerate(spikes):
            axes[i].matshow(spikes[layer].squeeze(1).T, cmap='binary')  # [neuron, time]
            axes[i].set_title('%s spikes' % layer)
            axes[i].set_xlabel('Time'); axes[i].set_ylabel('Index of neuron')
            axes[i].set_xticks(()); axes[i].set_yticks(())
            axes[i].set_aspect('auto')

        plt.tight_layout(); plt.show()
    """

    def __init__(
        self,
        dt: float = 1.0,
        batch_size: int = 1,
        learning: bool = True,
        reward_fn: Optional[Union[Type[AbstractReward], AbstractReward]] = None,
    ) -> None:
        # language=rst
        """
        Initializes network object.

        :param dt: Simulation timestep.
        :param batch_size: Mini-batch size.
        :param learning: Whether to allow connection updates. True by default.
        :param reward_fn: Optional class allowing for modification of reward in case of
            reward-modulated learning, or an object of such a class, built with your own
            options.
        """
        super().__init__()

        self.dt = dt
        self.batch_size = batch_size

        self.layers = {}
        self.connections = {}
        self.monitors = {}

        self.train(learning)

        if reward_fn is None or isinstance(reward_fn, AbstractReward):
            self.reward_fn = reward_fn
        else:
            self.reward_fn = reward_fn()

    def add_layer(self, layer: Nodes, name: Optional[str] = None) -> Nodes:
        # language=rst
        """
        Adds a layer of nodes to the network.

        :param layer: A subclass of the ``Nodes`` object.
        :param name: Logical name of layer, kept in ``layer.name``. If left out, the
            layer is called ``<class name>_<k>``, for example ``LIFNodes_1``.
        :return: The layer.
        """
        if name is None:
            name = self._automatic_name(layer, self.layers, type(layer).__name__)

        first = self.layers.get(name, layer)
        if first is not layer:
            built = [
                pair
                for pair, connection in self.connections.items()
                if any(
                    layer is first
                    for layer in (
                        connection.source,
                        connection.target,
                        *_signals(connection),
                    )
                )
            ]
            warnings.warn(
                f"The network already has a layer {name!r}. The new one replaces it."
                + (
                    f" The connections {built} were built on the first one and keep it: "
                    "its last spikes go on being used at every step. Build them again "
                    "on the new layer."
                    if built
                    else ""
                )
                + " To replace a layer on purpose, first do "
                f"`del network.layers[{name!r}]`.",
                stacklevel=2,
            )

        self.layers[name] = layer
        self.add_module(name, layer)
        self._tell_name(layer, name)

        layer.train(self.learning)
        layer.compute_decays(self.dt)
        layer.set_batch_size(self.batch_size)

        return layer

    def add_connection(
        self,
        connection: AbstractConnection,
        source: Optional[Union[str, Nodes]] = None,
        target: Optional[Union[str, Nodes]] = None,
    ) -> AbstractConnection:
        # language=rst
        """
        Adds a connection between layers of nodes to the network.

        ``source`` and ``target`` can be left out: the connection knows its two layers,
        and their names are looked up. Add the layers first.

        :param connection: A connection, for example what ``topology.MCC_Connection``
            returns.
        :param source: The connection's source layer, or its logical name.
        :param target: The connection's target layer, or its logical name.
        :return: The connection.
        """
        source = self._layer_name(connection, "source", source)
        target = self._layer_name(connection, "target", target)

        if self.connections.get((source, target), connection) is not connection:
            announce(
                f"The network already has a connection {(source, target)}. The new one "
                "replaces it, and the first one no longer acts. From BindsNET "
                f"{REMOVED} this will be an error. To replace it on purpose, first do "
                f"`del network.connections[{(source, target)}]`."
            )

        self.connections[(source, target)] = connection
        self.add_module(source + "_to_" + target, connection)

        connection.dt = self.dt
        connection.train(self.learning)

        return connection

    def add_monitor(
        self, monitor: AbstractMonitor, name: Optional[str] = None
    ) -> AbstractMonitor:
        # language=rst
        """
        Adds a monitor on a network object to the network.

        :param monitor: An instance of class ``Monitor``.
        :param name: Logical name of monitor object. If left out, the monitor is called
            ``monitor_<k>``, for example ``monitor_1``.
        :return: The monitor.
        """
        if name is None:
            name = self._automatic_name(monitor, self.monitors, "monitor")

        self.monitors[name] = monitor
        monitor.network = self
        monitor.dt = self.dt

        return monitor

    @staticmethod
    def _tell_name(layer: Nodes, name: str) -> None:
        # A layer class of a user may have a ``name`` that cannot be set, and keeps it. The
        # network finds its layers by the keys of ``layers``, never by ``layer.name``.
        own = getattr(type(layer), "name", None)
        if not (isinstance(own, property) and own.fset is None):
            layer.name = name

    @staticmethod
    def _automatic_name(item, group: dict, prefix: str) -> str:
        # language=rst
        """
        The name for an item that is added without one: the first free
        ``<prefix>_<k>``. An item that ``group`` already holds keeps its name, because
        under a second name it would act twice in every time step.
        """
        for name, other in group.items():
            if other is item:
                return name
        k = 1
        while f"{prefix}_{k}" in group:
            k += 1
        return f"{prefix}_{k}"

    def _layer_name(
        self, connection: AbstractConnection, role: str, given: Union[str, Nodes, None]
    ) -> str:
        # language=rst
        """
        The name of one of the two layers of a connection that is being added.

        :param role: ``"source"`` or ``"target"``.
        :param given: What the caller passed for it. A name is returned as it is, with a
            warning if it does not belong to the layer.
        """
        layer = getattr(connection, role)
        names = [name for name, other in self.layers.items() if other is layer]

        if isinstance(given, str):
            if given not in names:
                if given in self.layers:
                    built = f"the layer {names[0]!r}" if names else "another layer"
                    problem = f"the connection was built with {built} as its {role}"
                    effect = f"The spikes will arrive at {given!r}"
                else:
                    problem = "the network has no layer of that name"
                    effect = "The spikes arrive nowhere as long as there is none"
                if role == "source":
                    effect = "The spikes come from the layer it was built with"
                announce(
                    f"add_connection got {role}={given!r}, but {problem}. {effect}. From "
                    f"BindsNET {REMOVED} this will be an error. Add both layers first, "
                    "then leave out source and target to have the names looked up."
                )
            return given

        if given is not None and given is not layer:
            raise ValueError(
                f"The {role} given to add_connection is not the {role} layer that the "
                "connection was built with."
            )
        if not names:
            raise ValueError(
                f"The {role} layer of this connection is not in the network. Add it "
                "first, with add_layer."
            )
        if len(names) > 1:
            raise ValueError(
                f"The {role} layer of this connection is in the network under more than "
                f"one name: {', '.join(map(repr, names))}. Say which one is meant."
            )
        return names[0]

    def __setstate__(self, state: dict) -> None:
        # language=rst
        """
        Restores a pickled or copied network. The layers of one that BindsNET 0.3.5 or
        older saved do not have their names yet.
        """
        super().__setstate__(state)
        for name, layer in self.layers.items():
            if layer.name is None:
                self._tell_name(layer, name)

    def save(self, file_name: str) -> None:
        # language=rst
        """
        Serializes the network object to disk.

        .. note::
            The saved file is a Python pickle file holding the whole network
            object. Anyone who loads it with :py:func:`bindsnet.network.load`
            runs whatever code it contains, so treat a network file you share
            the same way you would treat a script you ask someone to run.

        :param file_name: Path to store serialized network object on disk.

        **Example:**

        .. code-block:: python

            import torch
            import matplotlib.pyplot as plt

            from pathlib          import Path
            from bindsnet.network import *
            from bindsnet.network import topology

            # Build simple network.
            network = Network(dt=1.0)

            X = nodes.Input(100)  # Input layer.
            Y = nodes.LIFNodes(100)  # Layer of LIF neurons.
            C = topology.MCC_Connection(source=X, target=Y, w=torch.rand(X.n, Y.n))  # Connection from X to Y.

            # Add everything to the network object.
            network.add_layer(layer=X, name='X')
            network.add_layer(layer=Y, name='Y')
            network.add_connection(connection=C, source='X', target='Y')

            # Save the network to disk.
            network.save(str(Path.home()) + '/network.pt')
        """
        torch.save(self, open(file_name, "wb"))

    def clone(self) -> "Network":
        # language=rst
        """
        Returns a cloned network object.

        :return: A copy of this network.
        """
        virtual_file = tempfile.SpooledTemporaryFile()
        torch.save(self, virtual_file)
        virtual_file.seek(0)
        # weights_only=False is required: this buffer holds the whole network
        # object, written by torch.save just above, so it is trusted by
        # construction. PyTorch 2.6 changed the default to True, which cannot
        # read it.
        return torch.load(virtual_file, weights_only=False)

    def _get_inputs(self, layers: Iterable = None) -> Dict[str, torch.Tensor]:
        # language=rst
        """
        Fetches outputs from network layers to use as input to downstream layers.

        :param layers: Layers to update inputs for. Defaults to all network layers.
        :return: Inputs to all layers for the current iteration.
        """
        inputs = {}

        if layers is None:
            layers = self.layers

        # Loop over network connections.
        for c in self.connections:
            if c[1] in layers:
                # Fetch source and target populations.
                source = self.connections[c].source
                target = self.connections[c].target

                if target.splits_input:
                    out = self.connections[c].compute(source.s)
                    out = _by_sign(out.reshape(self.batch_size, *target.shape))
                    inputs[c[1]] = inputs[c[1]] + out if c[1] in inputs else out
                    continue

                if not c[1] in inputs:
                    if target.s.is_cuda and not isinstance(target, CSRMNodes):
                        out = self.connections[c].compute(source.s)
                        inputs[c[1]] = self._first_input(out, target)
                        continue
                    if isinstance(target, CSRMNodes):
                        inputs[c[1]] = torch.zeros(
                            self.batch_size,
                            target.res_window_size,
                            *target.shape,
                            device=target.s.device,
                        )
                    else:
                        inputs[c[1]] = torch.zeros(
                            self.batch_size, *target.shape, device=target.s.device
                        )

                # Add to input: source's spikes multiplied by connection weights.
                if isinstance(target, CSRMNodes):
                    inputs[c[1]] += self.connections[c].compute_window(source.s)
                else:
                    inputs[c[1]] += self.connections[c].compute(source.s)

        return inputs

    def _first_input(self, out: torch.Tensor, target: Nodes) -> torch.Tensor:
        # ``out`` added to zeros, in a tensor of its own. One operation less on a GPU if
        # ``out`` has the form of that tensor already; -0.0 becomes 0.0 either way.
        shape = (self.batch_size, *target.shape)
        if (
            isinstance(out, torch.Tensor)
            and out.shape == shape
            and out.dtype is torch.get_default_dtype()
            and out.device == target.s.device
            and out.layout is torch.strided
            and out.is_contiguous()
        ):
            return out + 0.0
        total = torch.zeros(shape, device=target.s.device)
        total += out
        return total

    def _check_streams(self, streams: Dict[str, Stream], batch_size: int) -> None:
        # Without these checks a wrong stream runs on without a message, or fails with an
        # error that does not name it.
        seen = {}
        for name, stream in streams.items():
            if name not in self.layers:
                continue
            layer = self.layers[name]
            window = (
                [int(layer.res_window_size)] if isinstance(layer, CSRMNodes) else []
            )
            given = [stream.batch_size, *stream.shape]
            needed = [batch_size, *window, *layer.shape]
            if given != needed:
                raise ValueError(
                    f"The stream for layer {name!r} has steps of shape {given}, but the "
                    f"layer needs [batch, *shape] = {needed}"
                )
            if stream.dt is not None and stream.dt != self.dt:
                raise ValueError(
                    f"The stream for layer {name!r} was made with dt={stream.dt}, but "
                    f"the network has dt={self.dt}"
                )
            if id(stream) in seen:
                raise ValueError(
                    f"Layers {seen[id(stream)]!r} and {name!r} have the same stream, "
                    "which gives each step once; make one stream for each layer"
                )
            seen[id(stream)] = name

    @_outside_inference_mode
    @_tidy_when_stopped
    def run(
        self,
        inputs: Dict[str, Union[torch.Tensor, Stream]],
        time: int,
        one_step=False,
        **kwargs,
    ) -> None:
        # language=rst
        """
        Simulate network for given inputs and time.

        :param inputs: Dictionary of ``Tensor``s of shape ``[time, *input_shape]`` or
                      ``[time, batch_size, *input_shape]``. In place of a tensor, a
                      stream from ``bindsnet.encoding.streams`` makes the input step by
                      step during the run, which saves memory in long runs.
        :param time: Simulation time.
        :param one_step: Whether to run the network in "feed-forward" mode, where inputs
            propagate all the way through the network in a single simulation time step.
            Layers are updated in the order they are added to the network.

        Keyword arguments:

        :param Dict[str, torch.Tensor] clamp: Mapping of layer names to boolean masks if
            neurons should be clamped to spiking. The ``Tensor``s have shape
            ``[n_neurons]`` or ``[time, n_neurons]``. A clamped spike is a real spike
            for everything downstream: it is propagated through connections, enters
            the layer's spike trace (``x``) and therefore the learning rules, and is
            recorded by monitors. It does not reset the neuron's voltage or start its
            refractory period.
        :param Dict[str, torch.Tensor] unclamp: Mapping of layer names to boolean masks
            if neurons should be clamped to not spiking. The ``Tensor``s should have
            shape ``[n_neurons]`` or ``[time, n_neurons]``. A suppressed spike is
            removed before the trace update, so it leaves no trace.
        :param Dict[str, torch.Tensor] injects_v: Mapping of layer names to boolean
            masks if neurons should be added voltage. The ``Tensor``s should have shape
            ``[n_neurons]`` or ``[time, n_neurons]``.
        :param Union[float, torch.Tensor] reward: Scalar value used in reward-modulated
            learning.
        :param Dict[Tuple[str], torch.Tensor] masks: Mapping of connection names to
            boolean masks determining which weights to clamp to zero.
        :param Bool progress_bar: Show a progress bar while running the network.

        **Example:**

        .. code-block:: python

            import torch
            import matplotlib.pyplot as plt

            from bindsnet.network import Network
            from bindsnet.network.nodes import Input
            from bindsnet.network.monitors import Monitor

            # Build simple network.
            network = Network()
            network.add_layer(Input(500), name='I')
            network.add_monitor(Monitor(network.layers['I'], state_vars=['s']), 'I')

            # Generate spikes by running Bernoulli trials on Uniform(0, 0.5) samples.
            spikes = torch.bernoulli(0.5 * torch.rand(500, 500))

            # Run network simulation.
            network.run(inputs={'I' : spikes}, time=500)

            # Look at input spiking activity.
            spikes = network.monitors['I'].get('s')
            plt.matshow(spikes, cmap='binary')
            plt.xticks(()); plt.yticks(());
            plt.xlabel('Time'); plt.ylabel('Neuron index')
            plt.title('Input spiking')
            plt.show()
        """
        # Check input type
        assert type(inputs) == dict, (
            "'inputs' must be a dict of names of layers "
            + f"(str) and relevant input tensors. Got {type(inputs).__name__} instead."
        )
        # Parse keyword arguments.
        clamps = kwargs.get("clamp", {})
        unclamps = kwargs.get("unclamp", {})
        masks = kwargs.get("masks", {})
        injects_v = kwargs.get("injects_v", {})

        self._warn_of_unknown_names(inputs, kwargs)

        # Compute reward.
        if self.reward_fn is not None:
            kwargs["reward"] = self.reward_fn.compute(**kwargs)

        # Dynamic setting of batch size.
        if inputs != {}:
            inputs = dict(inputs)  # the caller's own stays as it is
            streams = {}
            flat = set()  # the inputs without a batch dimension
            images = set()  # those of them that are [time, *shape], shape of 2 or more
            for key in inputs:
                if isinstance(inputs[key], Stream):
                    streams[key] = inputs[key]
                    continue  # its steps are [batch, n_0, ...]
                if not isinstance(inputs[key], torch.Tensor):
                    raise TypeError(
                        f"inputs: {key!r} needs a tensor or a stream, not {type(inputs[key]).__name__}"
                    )
                # goal shape is [time, batch, n_0, ...]
                if inputs[key].dim() < 3:
                    flat.add(key)
                if len(inputs[key].size()) == 1:
                    # current shape is [n_0, ...]
                    # unsqueeze twice to make [1, 1, n_0, ...]
                    inputs[key] = inputs[key].unsqueeze(0).unsqueeze(0)
                elif len(inputs[key].size()) == 2:
                    # current shape is [time, n_0, ...]
                    # unsqueeze dim 1 so that we have
                    # [time, 1, n_0, ...]
                    inputs[key] = inputs[key].unsqueeze(1)
                elif key in self.layers:
                    layer = self.layers[key]
                    shape = tuple(layer.shape)
                    if isinstance(layer, CSRMNodes):  # it reads a window of steps
                        shape = (len(layer.resKernel), *shape)
                    if tuple(inputs[key].shape[1:]) == shape:
                        flat.add(key)
                        images.add(key)

            sizes = {
                key: (
                    x.batch_size
                    if key in streams
                    else 1 if key in images else x.size(1)
                )
                for key, x in inputs.items()
                if key in self.layers or len(inputs) == 1
            }
            batch_size = max(sizes.values(), default=self.batch_size)
            if streams:
                # A tensor for a batch says how many samples there are.
                given = max(
                    (n for k, n in sizes.items() if k not in streams), default=1
                )
                self._check_streams(streams, given if given > 1 else batch_size)
            if any(size not in (1, batch_size) for size in sizes.values()):
                raise ValueError(f"inputs: different batch sizes, {sizes}")
            for key in images:
                # With one channel and one sample, [time, 1, ...] is both.
                if batch_size != 1 or inputs[key].size(1) != 1:
                    inputs[key] = inputs[key].unsqueeze(1)
            for key, size in sizes.items():
                if size != batch_size:  # one sample for the whole batch
                    x = inputs[key]
                    inputs[key] = x.expand(x.size(0), batch_size, *x.shape[2:])
            if batch_size != self.batch_size:
                self._change_batch_size(batch_size, flat)

        # Effective number of timesteps.
        if not isinstance(time, (int, float, Number, torch.Tensor)):
            raise TypeError(f"time takes a number, not {time!r:.60}")
        timesteps = time_steps(time, self.dt)
        for key, x in inputs.items():
            if isinstance(x, Stream) or key not in self.layers:
                continue  # a stream makes its steps as they are asked for
            if len(x) < timesteps:
                raise ValueError(
                    f"inputs: {key!r} has {len(x)} time steps, and the run {timesteps}"
                )

        # Run synapse updates.
        if "a_minus" in kwargs:
            A_Minus = kwargs["a_minus"]
            kwargs.pop("a_minus")
            if isinstance(A_Minus, dict):
                A_MD = True
            else:
                A_MD = False
        else:
            A_Minus = None

        if "a_plus" in kwargs:
            A_Plus = kwargs["a_plus"]
            kwargs.pop("a_plus")
            if isinstance(A_Plus, dict):
                A_PD = True
            else:
                A_PD = False
        else:
            A_Plus = None

        for c in self.connections.values():
            if hasattr(c, "_learning"):
                # For an ``Updating`` sub-feature, which learns inside ``compute``.
                c.__dict__["_learning"] = self.learning

        self._check_signs()

        # Simulate network activity for `time` timesteps.
        for t in range(timesteps):
            # Get input to all layers (synchronous mode).
            current_inputs = {}
            if not one_step:
                current_inputs.update(self._get_inputs())

            for l in self.layers:
                # Update each layer of nodes.
                if l in inputs:
                    if l in current_inputs:
                        x = inputs[l][t]
                        if self.layers[l].splits_input:
                            x = _by_sign(x)
                        current_inputs[l] += x
                    elif isinstance(self.layers[l], AbstractInput):
                        current_inputs[l] = inputs[l][t]
                    else:
                        # The caller's own tensor, and the layer may write into it.
                        current_inputs[l] = inputs[l][t].clone()

                if one_step:
                    # Get input to this layer (one-step mode).
                    current_inputs.update(self._get_inputs(layers=[l]))

                # Inject voltage to neurons.
                inject_v = injects_v.get(l, None)
                if inject_v is not None:
                    if inject_v.ndimension() == 1:
                        self.layers[l].v += inject_v
                    else:
                        self.layers[l].v += inject_v[t]

                # Spike clamps for this step. The layer applies them inside
                # ``forward`` before updating its spike traces, so forced /
                # suppressed spikes are seen by the traces and hence by the
                # learning rules (see ``Nodes.forward``).
                clamp = clamps.get(l, None)
                if clamp is not None:
                    self.layers[l]._clamp = (
                        clamp if clamp.ndimension() == 1 else clamp[t]
                    )
                unclamp = unclamps.get(l, None)
                if unclamp is not None:
                    self.layers[l]._unclamp = (
                        unclamp if unclamp.ndimension() == 1 else unclamp[t]
                    )

                if l in current_inputs:
                    self.layers[l].forward(x=current_inputs[l])
                else:
                    self.layers[l].forward(
                        x=torch.zeros(
                            self.layers[l].s.shape, device=self.layers[l].s.device
                        )
                    )

            for c in self.connections:
                flad_m = False
                if A_Minus != None and ((isinstance(A_Minus, float)) or (c in A_Minus)):
                    if A_MD:
                        kwargs["a_minus"] = A_Minus[c]
                    else:
                        kwargs["a_minus"] = A_Minus
                    flad_m = True

                flad_p = False
                if A_Plus != None and ((isinstance(A_Plus, float)) or (c in A_Plus)):
                    if A_PD:
                        kwargs["a_plus"] = A_Plus[c]
                    else:
                        kwargs["a_plus"] = A_Plus
                    flad_p = True

                self.connections[c].update(
                    mask=masks.get(c, None), learning=self.learning, **kwargs
                )
                if flad_m:
                    kwargs.pop("a_minus")
                if flad_p:
                    kwargs.pop("a_plus")

            # # Get input to all layers.
            # current_inputs.update(self._get_inputs())

            # Record state variables of interest.
            for m in self.monitors:
                self.monitors[m].record()

        # An input layer holds the last step of the caller's tensor, which the caller may
        # fill again before the next run, where these spikes are delivered.
        for layer in self.layers.values():
            if isinstance(layer, Input):
                layer.s = layer.s.clone()

        # Re-normalize connections.
        for c in self.connections:
            self.connections[c].normalize()

    def _after_a_stop(self, stop: BaseException) -> None:
        # As at the end of a run, but the weights are not normalized. What a class of your
        # own refuses is told with ``stop``, the error that the user has to see.
        def let_go(layer):
            layer.s = layer.s.clone()

        def end_clamps(layer):  # those of a step that was not made
            for name in ("_clamp", "_unclamp"):
                if getattr(layer, name, None) is not None:
                    setattr(layer, name, None)

        layers, connections = self.layers.values(), self.connections.values()
        folded = [c for c in connections if isinstance(c, MulticompartmentConnection)]
        for tidy, parts in (
            (let_go, [layer for layer in layers if isinstance(layer, Input)]),
            (end_clamps, layers),
            (MulticompartmentConnection._drop_remembered, folded),
        ):
            for part in parts:
                try:
                    tidy(part)
                except Exception as error:
                    stop.add_note(
                        f"{type(part).__name__} could not be tidied up after the stop, "
                        f"so the next run may differ: {error!r}"
                    )

    def _made_in_inference_mode(self) -> bool:
        # In whole or in part. Torch counts no changes of a tensor that was made there.
        own = [*self.parameters(), *self.buffers()]
        for c in self.connections.values():
            own += [getattr(f, "value", None) for f in getattr(c, "pipeline", ())]
            shape = getattr(c, "topology", None)
            own += [getattr(shape, name) for name in getattr(shape, "state", ())]
        return any(isinstance(x, torch.Tensor) and change_count(x) is None for x in own)

    def _change_batch_size(self, batch_size: int, flat: set) -> None:
        # Every layer starts again from rest, and the recordings are emptied.
        old = {
            name: (layer.s, {x: getattr(layer, x) for x in _STATE if hasattr(layer, x)})
            for name, layer in self.layers.items()
            if not isinstance(layer, AbstractInput)
        }
        before, self.batch_size = self.batch_size, batch_size
        for layer in self.layers.values():
            layer.set_batch_size(batch_size)
        for monitor in self.monitors.values():
            monitor.reset_state_variables()
        if not batch_size:
            return  # no sample to compare with
        for name, (s, state) in old.items():
            layer = self.layers[name]
            active = s.any() or any(
                # The counter runs on below zero after the pause.
                (
                    (x > layer._refrac_rest).any()
                    if key == "refrac_count"
                    else (x != getattr(layer, key)[:1]).any()
                )
                for key, x in state.items()
            )
            if active:
                hint = (
                    " An input for a running batch has the shape [time, batch, *shape]; "
                    f"{', '.join(map(repr, sorted(flat)))} came without batch."
                    if flat
                    else ""
                )
                warnings.warn(
                    f"the batch size changes from {before} to {batch_size} while layer "
                    f"{name!r} is active: every layer starts again from rest.{hint} "
                    "Call reset_state_variables() first if that is what you want"
                )
                return

    def _check_signs(self) -> None:
        # A layer that wants excitation and inhibition apart gets one number per neuron from
        # each connection, so all its weights must have the same sign.
        for names, c in self.connections.items():
            if not c.target.splits_input:
                continue
            # The signs that a spike (1) and the offsets have on their way through the
            # features, and those of offsets that are given once for each target.
            signs, aside = {1}, set()
            for part in getattr(c, "pipeline", [c]):
                w = getattr(part, "value", getattr(part, "w", None))
                if getattr(part, "degrade_function", None) is not None:
                    continue  # the caller's function: its sign is not known
                own, op = _signs(w), getattr(part, "op", "mul")
                if own is None or not (own or getattr(part, "is_static", True)):
                    continue  # no numbers, or zeros that the feature will change
                if op in ("add", "sub"):
                    own = {-x for x in own} if op == "sub" else own
                    if getattr(part, "per_target", False):
                        aside |= own
                    else:
                        signs = signs | own
                elif len(own) == 2:
                    signs = own
                else:
                    signs = {x * y for x in signs for y in own}
                if part is c:  # an old connection, with its offset ``b``
                    aside |= _signs(getattr(c, "b", None)) or set()
                if len(signs | aside) == 2:
                    raise ValueError(
                        f"connection {names} has weights or offsets of both signs, and a "
                        f"{type(c.target).__name__} layer needs excitation and inhibition "
                        "from two connections, each of one sign"
                    )

    def _warn_of_unknown_names(self, inputs: dict, options: dict) -> None:
        # What ``run`` is given under a name the network does not have is not used, and a
        # connection to a layer that is not in the network passes on no spike.
        for option, x in (("inputs", inputs), *options.items()):
            kind = _NAMED_IN_RUN.get(option)
            if kind is None or not isinstance(x, dict):
                continue
            known = self.layers if kind == "layer" else self.connections
            unknown = [name for name in x if name not in known]
            if unknown:
                warnings.warn(
                    f"{option}: the network has no {kind} "
                    f"{', '.join(map(repr, unknown))}; it is not used"
                )
        layer = self.layers.get
        for names, c in self.connections.items():
            for signal in _signals(c):
                if not any(signal is mine for mine in self.layers.values()):
                    warnings.warn(
                        f"connection {names} reads a signal layer that is not in this "
                        "network: the rule goes on with what that layer held last"
                    )
            if layer(names[0]) is c.source and layer(names[1]) is c.target:
                continue
            for name, built_with in zip(names, (c.source, c.target)):
                if layer(name) is not built_with:
                    warnings.warn(
                        f"connection {names}: {name!r} is not the layer that the "
                        "connection was built with, whose spikes it reads"
                    )

    @_outside_inference_mode
    def load_state_dict(self, *args, **kwargs):
        # language=rst
        """
        As ``torch.nn.Module.load_state_dict``.
        """
        return super().load_state_dict(*args, **kwargs)

    @_outside_inference_mode
    def reset_state_variables(self) -> None:
        # language=rst
        """
        Reset state variables of objects in network.
        """
        for layer in self.layers:
            self.layers[layer].reset_state_variables()

        for connection in self.connections:
            self.connections[connection].reset_state_variables()

        for monitor in self.monitors:
            self.monitors[monitor].reset_state_variables()

    def scale_learning_rates(self, factor: Union[float, Sequence[float]]) -> None:
        # language=rst
        """
        Multiply the learning rates of the network by ``factor``: those of every learning
        rule on a ``MulticompartmentConnection``, see
        ``MCC_LearningRule.scale_learning_rates``. Connections of the older classes, such
        as ``Connection``, are not scaled; a warning names those that learn.

        :param factor: One number, or a pair for the pre- and the post-synaptic rate.
        """
        from bindsnet.learning.learning import NoOp  # here: a circular import

        rules, left_out = [], []
        for name, connection in self.connections.items():
            if isinstance(connection, AbstractMulticompartmentConnection):
                of_features = (
                    getattr(f, "learning_rule", None) for f in connection.pipeline
                )
                rules += [
                    r for r in of_features if r is not None
                ]  # a sub-feature: None
            elif not isinstance(connection.update_rule, NoOp):
                left_out.append(name)
        for rule in rules:
            rule._read_factor(factor)  # a refusal comes before any rate has changed
        for rule in rules:
            rule.scale_learning_rates(factor)
        if left_out:
            warnings.warn(
                f"scale_learning_rates does not change the rates of {left_out}: only a "
                "MulticompartmentConnection has them scaled"
            )

    def train(self, mode: bool = True) -> "torch.nn.Module":
        # language=rst
        """
        Sets the node in training mode.

        :param mode: Turn training on or off.

        :return: ``self`` as specified in ``torch.nn.Module``.
        """
        self.learning = mode
        return super().train(mode)
