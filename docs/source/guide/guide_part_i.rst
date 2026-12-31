.. _guide_part_i:


Part I: Creating and Adding Network Components
==============================================

Creating a Network
------------------

The :class:`bindsnet.network.Network` object is BindsNET's main offering. It is responsible for the coordination of
simulation of all its constituent components: neurons, synapses, learning rules, etc. To create one:

.. code-block:: python

    from bindsnet.network import Network

    network = Network()

The :py:class:`bindsnet.network.Network` object accepts optional keyword arguments :code:`dt`,
:code:`batch_size`, :code:`learning`, and :code:`reward_fn`.

The :code:`dt` argument specifies the simulation time step, which determines what temporal granularity, in milliseconds,
simulations are solved at. All simulation is done with the Euler method for the sake of computational simplicity. If
instability is encountered in your simulation, use a smaller :code:`dt` to resolve numerical instability.

The :code:`batch_size` argument specifies the expected minibatch size of the input data. However, since BindsNET
supports dynamics minibatch size, this argument can safely be ignored. It is used to initialize stateful neuronal
and synaptic variables, and may provide a small speedup if specified beforehand.

The :code:`learning` argument acts to enable or disable updates to adaptive parameters of network components; e.g.,
synapse weights or adaptive voltage thresholds. See :ref:`guide_part_ii` for more details.

The :code:`reward_fn` argument takes in class that specifies how a scalar reward signal will be computed and fed to the
network and its components. Typically, the output of this callable class will be used in certain "reward-modulated", or
"three-factor" learning rules. See :ref:`guide_part_ii` for more details.

Adding Network Components
-------------------------

BindsNET supports three categories of network component: *layers* of neurons (:code:`nodes`), *connections* between them
(:py:mod:`bindsnet.network.topology`), and *monitors* for recording the evolution of state variables
(:py:mod:`bindsnet.network.monitors`).

.. note::

    Names of components in a network are arbitrary, and need only be unique within their component group
    (:code:`layers`, :code:`connections`, and :code:`monitors`) in order to address them uniquely. We encourage our
    users to develop their own naming conventions, using whatever works best for them.

Creating and adding layers
**************************

To create a layer (or *population*) of nodes (in this case, leaky integrate-and-fire (LIF) neurons:

.. code-block:: python

    from bindsnet.network.nodes import LIFNodes

    # Create a layer of 100 LIF neurons with shape (10, 10).
    layer = LIFNodes(n=100, shape=(10, 10))

Each :py:mod:`bindsnet.network.nodes` object has many keyword arguments, but one of either :code:`n` (the number of
nodes in the layer, or :code:`shape` (the arrangement of the layer, from which the number of nodes can be computed) is
required. Other arguments for certain nodes objects include :code:`thresh` (scalar or tensor giving voltage threshold(s)
for the layer), :code:`rest` (scalar or tensor giving resting voltage(s) for the layer), :code:`traces` (whether to
keep track of "spike traces" for each neuron in the layer), and :code:`tc_decay` (scalar or tensor giving time
constant(s) of the layer's neurons' voltage decay).

To add a layer to the network, use the :code:`add_layer` function, and give it a name (a string) to call it by:

.. code-block:: python

    network.add_layer(
        layer=layer, name="LIF population"
    )

Such layers are kept in the dictionary attribute :code:`network.layers`, and can be accessed by the user; e.g., by
:code:`network.layers['LIF population']`.

The function returns the layer, and the layer keeps its name in :code:`layer.name`, so both steps fit in one line. If you
leave the name out, the layer gets one from its class and a number, such as :code:`LIFNodes_1`:

.. code-block:: python

    layer = network.add_layer(LIFNodes(n=100, shape=(10, 10)))
    print(layer.name)  # LIFNodes_1

The number depends on the order in which the layers are added. Give a name yourself to layers you feed input to, and in
networks you save.

A new layer with a name that is in use replaces the first one, with a warning: connections built on the first layer keep
it, and must be built again.

Other layer types include :py:class:`bindsnet.network.nodes.Input` (for user-specified input spikes),
:py:class:`bindsnet.network.nodes.McCullochPitts` (the McCulloch-Pitts neuron model),
:py:class:`bindsnet.network.nodes.AdaptiveLIFNodes` (LIF neurons with adaptive thresholds), and
:py:class:`bindsnet.network.nodes.IzhikevichNodes` (the Izhikevich neuron model). Any number of layers can be
added to the network.

Custom nodes objects can be implemented by sub-classing :py:class:`bindsnet.network.nodes.Nodes`, an abstract class with
common logic for neuron simulation. The functions :code:`forward(self, x: torch.Tensor)` (computes effects of input
data on neuron population; e.g., voltage changes, spike occurrences, etc.), :code:`reset_state_variables(self)` (resets neuron state
variables to default values), and :code:`compute_decays(self, dt)` (computes what depends on the time step) are the ones to
write. Each should also call the function of the same name in :py:class:`bindsnet.network.nodes.Nodes`, which takes care of
the spikes and their traces.

Creating and adding connections
*******************************

Connections can be added between different populations of neurons (a *projection*), or from a population back to itself
(a *recurrent* connection). :code:`MCC_Connection` makes an all-to-all connection, with one weight for every pair of
neurons:

.. code-block:: python

    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection

    # Create two populations of neurons, one to act as the "source"
    # population, and the other, the "target population".
    source_layer = Input(n=100)
    target_layer = LIFNodes(n=1000)

    # Connect the two layers.
    connection = MCC_Connection(source_layer, target_layer)

Both :code:`source` and :code:`target` are required. These must be objects that subclass
`bindsnet.network.nodes.Nodes`. Other arguments include :code:`w` (the weights; drawn at random between :code:`wmin` and
:code:`wmax` if you leave it out), :code:`b` (one bias per target neuron), :code:`wmin` and :code:`wmax` (the lowest and
highest weight allowed), :code:`update_rule` (a learning rule from :py:mod:`bindsnet.learning.MCC_learning`) with
:code:`nu` (its learning rates; without them the rule changes nothing), and :code:`norm` (what the absolute weights of
each target neuron, or of each kernel of a convolution, are made to sum to).

:code:`MCC_Connection` is a function. It returns a
:py:class:`bindsnet.network.topology.MulticompartmentConnection`, which has the attributes :code:`w`, :code:`b`,
:code:`wmin`, :code:`wmax` and :code:`norm`. There is one such function for each shape of connection:

- :code:`MCC_Connection`, :code:`MCC_SparseConnection` (stores only the weights that are not 0) and
  :code:`MCC_MeanFieldConnection` (every target neuron gets the mean of the source spikes times its own weight),
- convolutions: :code:`MCC_Conv1dConnection`, :code:`MCC_Conv2dConnection` and :code:`MCC_Conv3dConnection`,
- local connections: :code:`MCC_LocalConnection`, :code:`MCC_LocalConnection1D`, :code:`MCC_LocalConnection2D` and
  :code:`MCC_LocalConnection3D`,
- max pooling, which has no weights: :code:`MCC_MaxPool1dConnection`, :code:`MCC_MaxPool2dConnection` and
  :code:`MCC_MaxPool3dConnection`.

A convolution with a learning rule, for example:

.. code-block:: python

    from bindsnet.learning.MCC_learning import PostPre
    from bindsnet.network.topology import MCC_Conv2dConnection

    image = Input(shape=(1, 28, 28), traces=True)
    feature_maps = LIFNodes(shape=(8, 24, 24), traces=True)  # 8 kernels of size 5
    convolution = MCC_Conv2dConnection(
        image, feature_maps, kernel_size=5,
        wmin=0, wmax=1, update_rule=PostPre, nu=(1e-4, 1e-2)
    )

The older connection classes, such as :code:`Connection`, are deprecated and will be removed in BindsNET 0.5.0. See
:ref:`guide_moving` to change code that uses them.

To add a connection to the network, use the :code:`add_connection` function, and pass the names given to source and
target populations as :code:`source` and :code:`target` arguments. Make sure that the source and target neurons are
added to the network as well:

.. code-block:: python

    network.add_layer(
        layer=source_layer, name="A"
    )
    network.add_layer(
        layer=target_layer, name="B"
    )
    network.add_connection(
        connection=connection, source="A", target="B"
    )

A connection knows its two layers, so their names can be left out. This builds the same network:

.. code-block:: python

    network = Network()
    source_layer = network.add_layer(Input(n=100), name="A")
    target_layer = network.add_layer(LIFNodes(n=1000), name="B")
    connection = network.add_connection(MCC_Connection(source_layer, target_layer))

Add the layers first: a connection to a layer that is not in the network raises an error. You can also pass the layers
themselves as :code:`source` and :code:`target`.

Connections are kept in the dictionary attribute :code:`network.connections`, and can be accessed by the user; e.g., by
:code:`network.connections['A', 'B']`. If you write the names out, they must be those of the layers the connection was
built with (respectively, :code:`A` and :code:`B`): spikes arrive at the layer that has the name given as
:code:`target`. A wrong name gives a warning, and so does a second connection for the same two layers, which replaces the
first one. Both will be errors from BindsNET 0.5.0. There are no restrictions on the directionality
of connections; layer "A" may connect to layer "B", and "B" back to "A", or "A" may connect directly back to itself.

Features and shapes
*******************

A :code:`MulticompartmentConnection` passes the spikes through a list of *features*, in the order of the list: weights,
biases, masks and others, all in :py:mod:`bindsnet.network.topology_features`. The :code:`MCC_` functions above build the
usual lists for you. Build the list yourself to use other features. This connection multiplies the spikes by a weight
first, and then adds a bias:

.. code-block:: python

    import torch

    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MulticompartmentConnection
    from bindsnet.network.topology_features import Weight, Bias

    # Create two populations of neurons, one to act as the "source"
    # population, and the other, the "target population".
    source_layer = Input(n=100)
    target_layer = LIFNodes(n=1000)

    # Create 'pipeline' of features that spikes will pass through
    weights = Weight(name='weight_feature', value=torch.rand(100, 1000))
    bias = Bias(name='bias_feature', value=torch.rand(100, 1000))

    # Connect the two layers.
    connection = MulticompartmentConnection(
        source=source_layer, target=target_layer, device="cpu",
        pipeline=[weights, bias]
    )

A bias of shape :code:`[100, 1000]` has one value per synapse: target neuron :code:`j` gets the sum of column :code:`j` at every
time step, whether or not a spike arrived. For one value per target neuron, give the bias the shape :code:`[1000]`.

A feature may also change the spikes before they reach the weights. With :code:`ShortTermPlasticity` in the list, synapses
tire with use and recover; with :code:`tc_facil` above 0 they also strengthen for a short time. The first spike after a rest
arrives as :code:`U` times the weight:

.. code-block:: python

    from bindsnet.network.topology_features import ShortTermPlasticity

    # Time constants in ms. There are no defaults: synapses differ.
    tiring = ShortTermPlasticity(name='short_term', U=0.5, tc_rec=800.0, tc_facil=0.0)
    connection.insert_pipeline(tiring, 0)

:code:`Delay` lets spikes arrive later, by one time for all source neurons, one for each neuron or one for each
synapse. Learning rules then act on the arrivals. The time is added to the one step that a spike takes in :code:`Network.run`:

.. code-block:: python

    from bindsnet.network.topology_features import Delay

    # From 0 to 19 ms, one per source neuron; with the step of 1 ms, 1 to 20 ms in all.
    delay = Delay(name='delay', value=torch.randint(0, 20, source_layer.shape))
    connection.insert_pipeline(delay, 0)

For one delay per synapse give :code:`value` the shape of the weights,
:code:`torch.randint(0, 20, (source_layer.n, target_layer.n))`. It takes more time and memory, and needs the
:code:`Dense` shape. Such delays can learn, beside the weights and with a rule of their own:

.. code-block:: python

    from bindsnet.learning.MCC_learning import DelaySTDP

    delay = Delay(name='delay', value=10 * torch.rand(source_layer.n, target_layer.n), max_delay=10.0,
                  learning_rule=DelaySTDP, nu=(1.2e-4, 1.2e-2))

How the weights lie between the two layers is set by the connection's :code:`topology`, an object of
:py:mod:`bindsnet.network.shapes`. The default, :code:`Dense`, has one weight for every pair of neurons. A connection
with a new geometry is a subclass of :py:class:`bindsnet.network.shapes.base.Topology`; a new computation on each synapse
is a new feature.

Feature values (e.g., weights, biases) can be represented as sparse tensors for memory efficiency.
To enable sparse tensor support, set the sparse=True parameter when initializing the feature.

Example 1: One value shared by the whole batch, whatever the batch size. It is stored once:

.. code-block:: python

    weights = Weight(name='weight_feature', value=torch.rand(100, 1000), sparse=True)
    bias = Bias(name='bias_feature', value=torch.rand(100, 1000), sparse=True)


Example 2: A different value for each sample, with the batch dimension first:

.. code-block:: python

    weights = Weight(name='weight_feature', value=torch.rand(2, 100, 1000), sparse=True)  # Batch size = 2
    bias = Bias(name='bias_feature', value=torch.rand(2, 100, 1000), sparse=True)

A sparse Probability feature draws separately for each sample, so give it the batch_size parameter.

A learning rule changes only the values that are stored: a synapse that is missing at the start stays missing.

.. _sparse_memory:

Between layers with up to 2\ :sup:`28` pairs of neurons (16,384 by 16,384), a sparse weight saves memory before and after
a run, but not during it: while the network runs, the connection keeps the full matrix, because that is several times
faster. On a GPU, 12,000 by 12,000 neurons with 1% of the weights stored needed up to 597 MB, about as much as dense
weights (558 MB), and the older :code:`SparseConnection` 116 MB; with :code:`PostPre` the older class needed as much, too.
Between larger layers the matrix always stays sparse, and what would need the full one, such as a learning rate for
every pair of neurons, raises an error.

Note that subtraction and addition operations for sparse tensors are 90 times slower than those for dense tensors (tested on RTX 3060)

Specifying monitors
*******************

:py:class:`bindsnet.network.monitors.AbstractMonitor` objects can be used to record tensor-valued variables over the
course of simulation in certain network components. To create a monitor to monitor a single component:

.. code-block:: python

    from bindsnet.network import Network
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection
    from bindsnet.network.monitors import Monitor

    network = Network()

    source_layer = Input(n=100)
    target_layer = LIFNodes(n=1000)

    connection = MCC_Connection(source_layer, target_layer)

    # Create a monitor.
    monitor = Monitor(
        obj=target_layer,
        state_vars=("s", "v"),  # Record spikes and voltages.
        time=500,  # Length of simulation (if known ahead of time).
    )

The user must specify a layer or a connection from which to record, attributes of that
object to record (:code:`state_vars`), and, optionally, how many time steps the simulation(s) will last, in order to
save time by pre-allocating memory. 

To record the weights of a connection, monitor its :code:`w`:

.. code-block:: python

    from bindsnet.network.monitors import Monitor

    monitor = Monitor(obj=connection, state_vars=("w",), time=500)

To add a monitor to the network (thereby enabling monitoring), use the :code:`add_monitor` function of the
:py:class:`bindsnet.network.Network` class:

.. code-block:: python

    network.add_layer(
        layer=source_layer, name="A"
    )
    network.add_layer(
        layer=target_layer, name="B"
    )
    network.add_connection(
        connection=connection, source="A", target="B"
    )
    network.add_monitor(monitor=monitor, name="B")

The name given to the monitor is not important. It is simply used by the user to select from the monitor objects
controlled by a :code:`Network` instance. It can be left out, and the function returns the monitor:

.. code-block:: python

    monitor = network.add_monitor(Monitor(target_layer, state_vars=("s", "v"), time=500))  # named monitor_1

One can get the contents of a monitor by calling :code:`network.monitors[<name>].get(<state_var>)`, where
:code:`<state_var>` is a member of the iterable passed in for the :code:`state_vars` argument. This returns a tensor of
shape :code:`(time, n_1, ..., n_k)`, where :code:`(n_1, ..., n_k)` is the shape of the recorded state variable.

The :py:class:`bindsnet.network.monitors.NetworkMonitor` is used to record from many network components at once. To
create one:

.. code-block:: python

    from bindsnet.network.monitors import NetworkMonitor

    network_monitor = NetworkMonitor(
        network: Network,
        layers: Optional[Iterable[str]],
        connections: Optional[Iterable[Tuple[str, str]]],
        state_vars: Optional[Iterable[str]],
        time: Optional[int],
    )

The user must specify the network to record from, an iterable of names of layers (entries in :code:`network.layers`),
an iterable of 2-tuples referring to connections (entries in :code:`network.connections`), an iterable of tensor-valued
state variables to record during simulation (:code:`state_vars`), and, optionally, how many time steps the simulation(s)
will last, in order to save time by pre-allocating memory.

Similarly, one can get the contents of a network monitor by calling :code:`network.monitors[<name>].get()`. Note this
function takes no arguments; it returns a dictionary mapping network components to a sub-dictionary mapping state
variables to their tensor-valued recording.


:py:class:`bindsnet.network.monitors.AbstractMonitor` objects can also store sparse tensor-valued variables.
For example, spikes can be stored efficiently using a sparse monitor:

.. code-block:: python

    Monitor(
        network.layers[layer], state_vars=["s"], time=int(time / dt), device=device, sparse=True
    )


Performance Considerations:


While sparse tensors reduce the memory for recorded spikes when the percentage of non-zero values is below 4% (see table below),
there is a trade-off in computational speed. Benchmarks on an RTX 3070 GPU show:

* Sparse runtime: 1.2 seconds
* Dense runtime: 0.5 seconds

The dense implementation achieves 2x faster execution compared to sparse tensors in this configuration.

======================= ====================== ====================== ====================
Sparse (megabytes used) Dense (megabytes used) Ratio (Sparse/Dense) % % of non zero values
======================= ====================== ====================== ====================
15                      119                    13                     0.5
30                      119                    25                     1.0
45                      119                    38                     1.5
60                      119                    50                     2.0
75                      119                    63                     2.5
89                      119                    75                     3.0
104                     119                    87                     3.5
119                     119                    100                    4.0
134                     119                    113                    4.5
149                     119                    125                    5.0
164                     119                    138                    5.5
179                     119                    150                    6.0
194                     119                    163                    6.5
209                     119                    176                    7.0
224                     119                    188                    7.5
239                     119                    201                    8.0
253                     119                    213                    8.5
268                     119                    225                    9.0
283                     119                    238                    9.5
======================= ====================== ====================== ====================

This table and performance metrics were generated by :code:`examples/benchmark/sparse_vs_dense_tensors.py`

Running Simulations
-------------------

After building up a :code:`Network` object, the next step is to run a simulation. Here, the function
:code:`Network.run` comes into play. It takes arguments :code:`inputs` (a dictionary mapping names of
layers subclassing :code:`AbstractInput` to input data of shape :code:`[time, batch_size, *input_shape]`,
where :code:`input_shape` is the shape of the neuron population to which the data is passed), :code:`time`
(the number of simulation timesteps, generally thought of as milliseconds), and a number of keyword
arguments, including :code:`clamp` (and :code:`unclamp`), used to force neurons to spike (or not spike)
at any given time step, :code:`reward`, for supplying to reward-modulated learning rules, and :code:`masks`,
a dictionary mapping connections to boolean tensors specifying which synapses weights to clamp to zero.

Building on the previous parts of this guide, we present a simple end-to-end example of simulating a
two-layer, input-output spiking neural network.

.. code-block:: python

    import torch
    import matplotlib.pyplot as plt
    from bindsnet.network import Network
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection
    from bindsnet.network.monitors import Monitor
    from bindsnet.analysis.plotting import plot_spikes, plot_voltages

    # Simulation time.
    time = 500

    # Create the network.
    network = Network()

    # Create and add input, output layers.
    source_layer = Input(n=100)
    target_layer = LIFNodes(n=1000)

    network.add_layer(
        layer=source_layer, name="A"
    )
    network.add_layer(
        layer=target_layer, name="B"
    )

    # Create connection between input and output layers.
    forward_connection = MCC_Connection(
        source=source_layer,
        target=target_layer,
        w=0.05 + 0.1 * torch.randn(source_layer.n, target_layer.n),  # Normal(0.05, 0.01) weights.
    )

    network.add_connection(
        connection=forward_connection, source="A", target="B"
    )

    # Create recurrent connection in output layer.
    recurrent_connection = MCC_Connection(
        source=target_layer,
        target=target_layer,
        w=0.025 * (torch.eye(target_layer.n) - 1), # Small, inhibitory "competitive" weights.
    )

    network.add_connection(
        connection=recurrent_connection, source="B", target="B"
    )

    # Create and add input and output layer monitors.
    source_monitor = Monitor(
        obj=source_layer,
        state_vars=("s",),  # Record spikes and voltages.
        time=time,  # Length of simulation (if known ahead of time).
    )
    target_monitor = Monitor(
        obj=target_layer,
        state_vars=("s", "v"),  # Record spikes and voltages.
        time=time,  # Length of simulation (if known ahead of time).
    )

    network.add_monitor(monitor=source_monitor, name="A")
    network.add_monitor(monitor=target_monitor, name="B")

    # Create input spike data, where each spike is distributed according to Bernoulli(0.1).
    input_data = torch.bernoulli(0.1 * torch.ones(time, source_layer.n)).bool()
    inputs = {"A": input_data}

    # Simulate network on input data.
    network.run(inputs=inputs, time=time)

    # Retrieve and plot simulation spike, voltage data from monitors.
    spikes = {
        "A": source_monitor.get("s"), "B": target_monitor.get("s")
    }
    voltages = {"B": target_monitor.get("v")}

    plt.ioff()
    plot_spikes(spikes)
    plot_voltages(voltages, plot_type="line")
    plt.show()

This script will result in figures that looks something like this:

.. image:: spikes.png
.. image:: voltages.png

Notice that, in the voltages plot, no voltage goes above -52mV, the default threshold of the :code:`LIFNodes` object.
After hitting this point, neurons' voltage is reset to -64mV, which can also be seen in the figure.

Long Runs and Large Inputs
--------------------------

An encoder makes the input of the whole run before it starts, one byte for each input and time step. That is little for a
small image over 250 steps (0.2 MB), but 328 MB for an input of 2 x 128 x 128 over 10,000 steps, for each sample. A
*stream* makes the same input one step at a time while the network runs, and keeps one step in memory. It goes into
:code:`inputs` where the tensor goes:

.. code-block:: python

    import torch
    from bindsnet.encoding import PoissonStream
    from bindsnet.network import Network
    from bindsnet.network.monitors import Monitor
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MulticompartmentConnection
    from bindsnet.network.topology_features import Weight

    network = Network()
    source_layer = network.add_layer(Input(shape=(2, 128, 128)), name="A")
    target_layer = network.add_layer(LIFNodes(n=100), name="B")
    weight = Weight("weight", value=0.003 * torch.rand(source_layer.n, target_layer.n))
    network.add_connection(
        MulticompartmentConnection(source_layer, target_layer, "cpu", [weight])
    )
    monitor = network.add_monitor(Monitor(target_layer, state_vars=["s"]))

    # Firing rates in Hz, of shape [batch_size, *shape of the layer].
    rates = 20 * torch.rand(1, 2, 128, 128)

    network.run(inputs={"A": PoissonStream(rates)}, time=10_000)
    print(monitor.get("s").sum())

There is one stream for each encoder: :code:`PoissonStream`, :code:`BernoulliStream`, :code:`RankOrderStream`,
:code:`SingleStream` and :code:`RepeatStream`, all in :py:mod:`bindsnet.encoding.streams`. The first dimension of the data
is always the batch, and each sample is encoded by itself. To read input from elsewhere, for example a file of events that
is too large to load, write a subclass of :code:`Stream` whose method
:code:`step(t)` returns the input of time step :code:`t`.

For the input of this example, the Poisson encoder needed 1.6 GB of memory at its peak and the stream 0.3 MB, however long
the run. The time is close: with Poisson and Bernoulli streams, whole runs of a small network took up to 6% longer than
with the encoders, on a CPU and on an A100 GPU. The regular trains (:code:`true_poisson=False`) took up to 11% longer on the
GPU; on the CPU they were as fast or faster, in a third of the time for this input.

- Use a stream for long runs and large inputs, above all on a GPU, where memory is short.
- Use an encoder for short runs, to look at the spikes or keep them, and to give a network the same spikes twice.
- Every run starts the stream again. The random streams draw new spikes each time.
- A stream draws its random numbers during the run, among those of the network. Two different networks can therefore get
  different spikes from one seed. Give each stream a generator of its own to compare them on the same spikes:
  :code:`PoissonStream(rates, generator=torch.Generator().manual_seed(0))`.

Simulation Notes
----------------

The simulation of all network components is *synchronous* (*clock-driven*); i.e., all components are updated at each
time step. Other frameworks use *event-driven* simulation, where spikes can occur at arbitrary times instead of at
regular multiples of :code:`dt`. We chose clock-driven simulation due to ease of implementation and for computational
efficiency considerations.

During a simulation step, input to each layer is computed as the sum of all outputs from layers connecting to it
(weighted by synapse weights) from the *previous* simulation time step (implemented by the :code:`_get_inputs` method
of the :py:class:`bindsnet.network.Network` class). This model allows us to decouple network components and perform
their simulation separately at the temporal granularity of chosen :code:`dt`, interacting only between simulation steps.

This is a strict departure from the computation of *deep neural networks* (DNNs), in which an ordering of layers is
supposed, and layers' activations are computed *in sequence* from the shallowest to the deepest layer in a single time
step, with the exclusion of recurrent layers, whose computations are still ordered in time.


Lowering precision
------------------

You can choose the precision for the weights.
It can be specified as the :code:`value_dtype` parameter of the Weight class.

.. code-block:: python

    MulticompartmentConnection(
        ...
        pipeline=[
            Weight(
                'weight',
                w,
                value_dtype=torch.float16,
                ...
            )
        ]
    )

Below is the performance statistics for float16 and float32.

The data was obtained by running examples/benchmark/lowering_precision.py


.. code-block:: text

    precision: float32
    Time (sec) | GPU memory (Mb)
    19.7812    | 52
    19.4812    | 52
    19.0769    | 52
    19.1530    | 52
    Average time: 19.373075
    Average memory: 52.0

    precision: float16
    Time (sec) | GPU memory (Mb)
    19.5023    | 49
    20.5734    | 49
    19.8735    | 49
    19.8931    | 49
    Average time: 19.960575
    Average memory: 49.0


As you can see, reducing from float32 to float16 does not provide a significant advantage in terms of time or memory.
The float16 option only reduces memory usage by 6%.


Convolutions on newer GPUs
--------------------------

On NVIDIA GPUs from the Ampere generation on, for example an A100, PyTorch computes convolutions faster but less exactly
by default: it rounds the inputs to about three decimal digits (TF32, 10 bits of mantissa). This also applies to the
convolutional connections of BindsNET. Whether it matters depends on the GPU and on the sizes. In our tests most sizes
gave the same error as in full precision, about 0.000001. But a small 3D convolution with outputs up to 4.4 was off by up
to 0.0012 on an A100 and an L40S, and a 2D convolution with a 16 by 16 kernel and outputs up to 26 was off by up to 0.0026
on the L40S only. The voltages of a network can therefore differ slightly between GPUs, and a small difference can move a
spike. If you need full :code:`float32` precision, switch it off at the start of your program:

.. code-block:: python

    torch.backends.cudnn.allow_tf32 = False

The setting holds for the whole program, so for all other PyTorch code in it too. BindsNET does not change it. Dense
connections use matrix products, which PyTorch computes in full precision by default.
