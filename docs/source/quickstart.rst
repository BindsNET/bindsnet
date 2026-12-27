Quickstart
==========

Check out some example use cases for BindsNET in the :code:`examples/` folder
(`link <https://github.com/BindsNET/bindsnet/tree/master/examples>`_). For example, changing directory to
`[bindsnet-root]/examples/mnist` and running the following will result in a near-replication of the architecture of
`Diehl & Cook 2015 <https://www.frontiersin.org/articles/10.3389/fncom.2015.00099/full>`_:

.. code-block:: bash

	python eth_mnist.py [options]


The token :code:`[options]` should be replaced with any command-line arguments you'd like to use to modify the behavior
of the program.

A first network
---------------

Two layers, one connection that learns, and a run of 250 ms:

.. code-block:: python

    import torch

    from bindsnet.encoding import poisson
    from bindsnet.learning.MCC_learning import PostPre
    from bindsnet.network import Network
    from bindsnet.network.monitors import Monitor
    from bindsnet.network.nodes import Input, LIFNodes
    from bindsnet.network.topology import MCC_Connection

    network = Network()
    source = network.add_layer(Input(n=100, traces=True), name="input")
    target = network.add_layer(LIFNodes(n=10, traces=True), name="output")
    network.add_connection(
        MCC_Connection(
            source, target, wmin=0, wmax=1, norm=40,
            update_rule=PostPre, nu=(1e-4, 1e-2)
        )
    )
    monitor = network.add_monitor(Monitor(target, state_vars=["s"]))

    rates = 60 * torch.rand(100)  # one firing rate in Hz for each input neuron
    spikes = poisson(rates, time=250, spike_dtype=torch.bool)
    network.run(inputs={"input": spikes}, time=250)
    print(monitor.get("s").sum())  # number of output spikes

The :ref:`guide_part_i` explains these parts. If you have code that uses :code:`Connection` or another of the older
connection classes, see :ref:`guide_moving`.
