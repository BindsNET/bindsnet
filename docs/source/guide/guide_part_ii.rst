.. _guide_part_ii:

Part II: Creating and Adding Learning Rules
===========================================

What is considered a learning rule?
-----------------------------------

Learning rules are necessary for the automated adaption of network parameters during simulation. At present, BindsNET
supports two different categories of learning rules:

- **Two factor**: Associative learning takes place based on pre- and post-synaptic neural activity. Examples include:
    - The typical example is `Hebbian learning <https://en.wikipedia.org/wiki/Hebbian_theory>`_, which may be
      summarized as "Cells that fire together wire together." That is, co-active neurons causes their connection
      strength to increase.
    - `Spike-timing-dependent plasticity <http://www.scholarpedia.org/article/Spike-timing_dependent_plasticity>`_
      (STDP) stipulates that the ordering of pre- and post-synaptic spikes matters. A synapse is strengthened if the
      pre-synaptic neuron fires *before* the post-synaptic neuron, and, conversely, is weakened if it fires *after* the
      post-synaptic neuron. The magnitude of these updates is a decreasing function of the time between pre- and
      post-synaptic spikes.
- **Three factor**: In addition to associating pre- and post-synaptic neural activity, a third factor is introduced which modulates plasticity on a more global level; e.g., for all synapses in the network. Examples include:
    - `(Reward, error, attention)-modulated (Hebbian learning, STDP) <https://www.sciencedirect.com/science/article/pii/S0959438817300612>`_:
      The same learning rules described above are modulated by the presence of global signals such as reward, error, or
      attention, which can be variously defined in machine learning or reinforcement learning contexts. These signals
      act to gate plasticity, turning it on or off and switching its sign and magnitude, based on the task at hand.

The above are examples of local learning rules, where the information needed to make updates are thought to be available
at the synapse. For example, pre- and post-synaptic neurons are adjacent to synapses, rendering their spiking activity
accessible, whereas chemical signals like dopamine (hypothesized to be a reward prediction error (RPE) signal) are
widely distributed across certain neuron populations; i.e., they are *globally* available. This is in contrast to
learning algorithms like back-propagation, where per-synapse error signals are derived by computing backwards from a
loss function at the network's output layer. Such error derivation is thought to be biologically implausible, especially
compared to the two- and three-factor rules mentioned above.

Creating a learning rule in BindsNET
------------------------------------

Learning rules change the weights of a connection while the network runs. The rules are in
:py:mod:`bindsnet.learning.MCC_learning`. To give a connection a STDP learning rule:

.. code-block:: python

    from bindsnet.learning.MCC_learning import PostPre
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection

    # Create two populations of neurons, one to act as the "source"
    # population, and the other, the "target population".
    # Neurons involved in certain learning rules must record synaptic
    # traces, a vector of short-term memories of the last emitted spikes.
    source_layer = Input(n=100, traces=True)
    target_layer = LIFNodes(n=1000, traces=True)

    # Connect the two layers.
    connection = MCC_Connection(
        source_layer, target_layer, wmin=0, wmax=1, norm=50,
        update_rule=PostPre, nu=(1e-4, 1e-2)
    )

The connection may be added to a :code:`Network` instance as usual. :code:`update_rule` is the class of the rule, and
:code:`nu` is a pair of learning rates, for pre- and post-synaptic events: factors which set how quickly the weights
change. Without :code:`nu` both rates are 0, and nothing is learned.

Two more arguments matter for learning. :code:`reduction` says how the changes of the samples of a batch are put
together; by default they are summed. :code:`weight_decay` is the fraction of each weight that is lost at every time step;
by default there is none.

The rules are :code:`PostPre`, :code:`WeightDependentPostPre`, :code:`Hebbian`, :code:`DiehlAndCook`, :code:`MSTDP`
(reward-modulated STDP), :code:`MSTDPET` (reward-modulated STDP with eligibility traces), :code:`Rmax` (a reward rule for
stochastic neurons), :code:`InhibitorySTDP` (for negative weights: inhibition that matches excitation and holds the
firing rate near a chosen value; with :code:`rate_control=0.01` the average rate comes to it), :code:`BTSP`
(behavioral time scale plasticity: one plateau strengthens the inputs of the seconds around it),
:code:`TripletSTDP` (STDP that follows the firing rate), and :code:`NoOp` (no learning). The papers and
equations are in :doc:`../models_spec`. Each of the two rates in
:code:`nu` may be a tensor with one rate per weight, and :code:`network.scale_learning_rates(0.99)` lowers the
rates of all these rules during training. To write your own rule, subclass :code:`MCC_LearningRule` in that module; the
end of :code:`bindsnet/learning/README.md` shows how.

Rules on a feature
------------------

In a :code:`MulticompartmentConnection` that you build from features, the learning rule belongs to a feature. Here the
weight learns with :code:`PostPre`. The bias has no learning rule, so it stays as it is.

.. code-block:: python

    import torch

    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MulticompartmentConnection
    from bindsnet.network.topology_features import Bias, Weight
    from bindsnet.learning.MCC_learning import PostPre

    # Create two populations of neurons, one to act as the "source"
    # population, and the other, the "target population".
    # Neurons involved in certain learning rules must record synaptic
    # traces, a vector of short-term memories of the last emitted spikes.
    source_layer = Input(n=100, traces=True)
    target_layer = LIFNodes(n=1000, traces=True)

    # Create 'pipeline' of features that spikes will pass through
    weights = Weight(name='weight_feature', value=torch.rand(100, 1000),
                      learning_rule=PostPre, nu=(1e-4, 1e-2))
    bias = Bias(name='bias_feature', value=torch.rand(100, 1000))

    # Connect the two layers.
    connection = MulticompartmentConnection(
        source=source_layer, target=target_layer, device="cpu",
        pipeline=[weights, bias]
    )

A connection built in this way does not call its rules by itself when you call :code:`connection.update()` by hand: pass
:code:`learning=True`. :code:`Network.run` passes it for you.
