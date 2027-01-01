.. _guide_moving:

Moving from the older connection classes
========================================

BindsNET has two sets of connections. The newer one is a set of functions whose names begin with :code:`MCC_`. Each
returns a :py:class:`bindsnet.network.topology.MulticompartmentConnection`. The older set is one class for each shape,
such as :code:`Connection` or :code:`Conv2dConnection`, with the learning rules of :code:`bindsnet.learning`. The older
classes and their rules are deprecated since BindsNET 0.4.0 and will be removed in 0.5.0. Until then they work as before,
and each gives a :code:`FutureWarning` the first time it is used. This page shows how to change code that uses them.

A first example
---------------

Old:

.. code-block:: python

    from bindsnet.learning import PostPre
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import Connection

    source = Input(n=100, traces=True)
    target = LIFNodes(n=10, traces=True)
    connection = Connection(source, target, wmin=0, wmax=1, update_rule=PostPre, nu=(1e-4, 1e-2))

New:

.. code-block:: python

    from bindsnet.learning.MCC_learning import PostPre
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection

    source = Input(n=100, traces=True)
    target = LIFNodes(n=10, traces=True)
    connection = MCC_Connection(source, target, wmin=0, wmax=1, update_rule=PostPre, nu=(1e-4, 1e-2))

The names of the connections
----------------------------

Import each new name from :code:`bindsnet.network.topology`.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Old
     - New
     - What differs
   * - :code:`Connection`
     - :code:`MCC_Connection`
     - :code:`MSTDP` differs in the last digits.
   * - :code:`SparseConnection`
     - :code:`MCC_SparseConnection`
     - Learning changes only the stored weights. The old class also fills in missing synapses. :code:`norm` works.
       :code:`MSTDP` may differ in the last digits, and so may any rule if the input holds numbers other than 0 and 1.
       A run without learning may need as much memory as dense weights (:ref:`why <sparse_memory>`).
   * - :code:`MeanFieldConnection`
     - :code:`MCC_MeanFieldConnection`
     - A given :code:`b` is added. Weights that you do not give are drawn between :code:`wmin` and :code:`wmax`.
       No learning rule works on it, and :code:`Dales_rule` raises an error.
   * - :code:`Conv1dConnection`
     - :code:`MCC_Conv1dConnection`
     - Learns the right weights with more than one input channel.
   * - :code:`Conv2dConnection`
     - :code:`MCC_Conv2dConnection`
     - With a dilation above 1, the size of the target layer has to count the dilation.
   * - :code:`Conv3dConnection`
     - :code:`MCC_Conv3dConnection`
     - Learns the right weights with more than one input channel, and with kernels or padding that differ between the
       dimensions.
   * - :code:`LocalConnection`
     - :code:`MCC_LocalConnection`
     - Reads the right inputs when height and width of the input differ. With a :code:`wmin` other than 0 there are still
       no weights outside the receptive fields, and weights that you give there are set to 0, with a warning.
       :code:`Network.run(masks=...)` adds to its mask. :code:`MSTDP` differs in the last digits.
   * - :code:`LocalConnection1D`, :code:`2D`, :code:`3D`
     - :code:`MCC_LocalConnection1D`, :code:`2D`, :code:`3D`
     - Learns the right weights with more than one input channel, and with :code:`MSTDPET` also with a kernel that
       differs between the dimensions. A given :code:`b` is added.
   * - :code:`MaxPool1dConnection`, :code:`MaxPool2dConnection`
     - :code:`MCC_MaxPool1dConnection`, :code:`MCC_MaxPool2dConnection`
     - :code:`w`, :code:`b`, :code:`norm`, :code:`wmin` and :code:`wmax` raise an error. The old classes ignore them. (An
       :code:`update_rule` is an error in both.) A target layer of the wrong size raises an error.
   * - :code:`MaxPoo3dConnection`
     - :code:`MCC_MaxPool3dConnection`
     - The spelling of the name. Otherwise as above.
   * - :code:`MulticompartmentConnection`
     - unchanged
     -

:code:`PermuteConnection` and :code:`ConstantPad2dConnection` of :code:`bindsnet.conversion` are only for conversion from
an ANN.

The arguments
-------------

:code:`source`, :code:`target`, :code:`w`, :code:`wmin`, :code:`wmax`, :code:`norm`, :code:`nu`, :code:`reduction`,
:code:`weight_decay`, :code:`w_dtype`, :code:`Dales_rule` and the options of a learning rule (:code:`tc_plus`,
:code:`tc_minus`, :code:`tc_e_trace`, :code:`x_tar`, :code:`mu`, :code:`tc_c`, :code:`zero_lag`) keep their names.
Weights that you do not give are the same random draw from the same seed (for the mean field, see above).

- :code:`update_rule`: pass the rule of the same name from :code:`bindsnet.learning.MCC_learning`. A rule of
  :code:`bindsnet.learning` is replaced by that one, with a :code:`FutureWarning`.
- :code:`b` becomes a :code:`Bias` feature with one number per target neuron (per output channel of a convolution).
- :code:`Dales_rule` now keeps the signs that you give. In the older classes it does not work: it sets every weight
  to 0.
- :code:`reduction` now also counts for :code:`MSTDP` and :code:`MSTDPET` on convolutions, and for :code:`MSTDPET` on
  :code:`LocalConnection1D`, :code:`2D` and :code:`3D`; the old classes ignore it there.
- :code:`zero_lag` now also counts for :code:`MSTDP` and :code:`MSTDPET` on :code:`LocalConnection1D`, :code:`2D` and
  :code:`3D`; the old classes ignore it there.
- :code:`norm` divides by the sum of the absolute weights. The old convolution and local classes divide by the plain sum,
  so results differ there if weights are negative.
- :code:`decay` never changed the weights of a weighted connection, and now gives a warning. Use :code:`weight_decay`.
  (For max pooling, :code:`decay` is the decay of the spike counts, as before.)

The attributes
--------------

.. list-table::
   :header-rows: 1

   * - Old
     - New
   * - :code:`c.w`, :code:`c.wmin`, :code:`c.wmax`, :code:`c.norm`
     - the same. :code:`wmin` and :code:`wmax` are a number or a tensor, as you gave them (a tensor that holds one number
       is read as a number). The :code:`w` of a sparse
       connection is for reading; to change it, assign a new tensor to :code:`c.w`.
   * - :code:`c.b`
     - the same if you gave :code:`b`. Without it :code:`c.b` is :code:`None`. The old convolutions and
       :code:`LocalConnection` hold zeros, and :code:`LocalConnection1D`, :code:`2D` and :code:`3D` an empty tensor.
   * - :code:`c.kernel_size`, :code:`c.stride`, :code:`c.padding`, :code:`c.dilation`, :code:`c.n_filters`,
       :code:`c.conv_size`, :code:`c.locations`
     - :code:`c.topology.kernel_size` and so on. Sizes are one number per dimension, also in one dimension, where the old
       classes hold a plain number.
   * - :code:`network.parameters()`
     - does not list the weights. Read them from :code:`c.w` or from :code:`network.state_dict()`.
   * - :code:`c.firing_rates` (max pooling)
     - :code:`c.topology.firing_rates`. To record it, use :code:`Monitor(c.topology, ["firing_rates"])`.
   * - :code:`isinstance(c, Conv2dConnection)`
     - :code:`isinstance(c.topology, Conv)`. The new names are functions, not classes.

The shapes are in :code:`bindsnet.network.shapes`: :code:`Dense` (also for :code:`MCC_LocalConnection` and the sparse
connection), :code:`Mean`, :code:`Conv`, :code:`Local` and :code:`MaxPool`. :code:`Conv`, :code:`Local` and
:code:`MaxPool` stand for one, two and three dimensions; :code:`len(c.topology.kernel_size)` tells which.

.. code-block:: python

    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.shapes import Conv
    from bindsnet.network.topology import MCC_Conv2dConnection

    connection = MCC_Conv2dConnection(
        Input(shape=(1, 8, 8)), LIFNodes(shape=(4, 6, 6)), kernel_size=3
    )
    assert isinstance(connection.topology, Conv)
    print(connection.topology.kernel_size)  # (3, 3)

A class of your own
-------------------

The base classes :code:`AbstractConnection` and :code:`bindsnet.learning.LearningRule` will be removed in 0.5.0 too, so a
class of your own needs a new parent, also if that is one of the older classes.

If you subclassed a connection class to change how spikes cross the weights, subclass its shape instead, and pass an
object of it as :code:`topology=`:

.. code-block:: python

    import torch

    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.shapes import Conv
    from bindsnet.network.topology import MulticompartmentConnection
    from bindsnet.network.topology_features import Weight


    class Doubled(Conv):
        def apply(self, s, a, bias=None):
            return 2 * super().apply(s, a, bias)


    connection = MulticompartmentConnection(
        Input(shape=(1, 8, 8)),
        LIFNodes(shape=(4, 6, 6)),
        device="cpu",
        pipeline=[Weight("w", torch.rand(4, 1, 3, 3))],
        topology=Doubled(kernel_size=3),
    )

A learning rule of your own becomes a subclass of :code:`bindsnet.learning.MCC_learning.MCC_LearningRule` with an
:code:`update` method. It then works on every shape that learns. See the end of :code:`bindsnet/learning/README.md`.

Will the results be the same?
-----------------------------

From the same seed, on a CPU with one sample per batch, the new connections give the same numbers as the old ones, bit for
bit, with these exceptions:

- :code:`MSTDP` on :code:`Connection`, :code:`SparseConnection` and :code:`LocalConnection` differs in the last digits.
  In a long run a spike can then move, and from there the two runs part.
- :code:`Rmax` gives other weights than the old rule unless the network runs with :code:`one_step=True` and the source
  layer is added before the target. The new rule reads the trace of the spikes that have reached the target; the old one
  reads it one step too early. Both need :code:`tc_trace` of the source equal to :code:`tc_decay` of the target.
- The cases in the two tables above where the old classes are wrong, or where the new ones do something else.

With more samples per batch, or on a GPU, the numbers are equal up to rounding.

Calls by hand and saved networks
--------------------------------

- A connection from an :code:`MCC_` function learns when you call its :code:`update()` by hand, as before. A
  :code:`MulticompartmentConnection` that you build from features does so only with :code:`update(learning=True)`.
- A :code:`state_dict` saved from a network with an old class loads into the same network built with the new function.
  Give :code:`b` to the new function if the saved bias is not 0. (The old mean field ignores :code:`b` and does not save
  it, so load its file into a connection built without :code:`b`.)
- A network saved whole with :code:`Network.save` still opens with the old classes in it, with a :code:`FutureWarning`.
  From 0.5.0 it will not open. Before that, load it, save its :code:`state_dict`, and load that into the same network built
  with the new functions.
