.. _guide_delay_lines:

A network that starts from its wiring: delays, small groups, two readouts
=========================================================================

Most examples of BindsNET use one network: every input reaches every neuron, all neurons compete with each other, and a
learning rule has to find the rest. The example :code:`examples/delay_lines/delay_lines.py` shows two networks whose
*wiring* already does much of the work, one for spoken digits (the Spiking Heidelberg Digits) and one for handwritten
digits (MNIST). Beside each it prints what every accuracy should be compared with.

.. code-block:: shell

    pip install h5py  # only for the spoken digits
    python examples/delay_lines/delay_lines.py --data shd
    python examples/delay_lines/delay_lines.py --data mnist

The wiring, and the feature that makes it
-----------------------------------------

**Delayed copies of the input.** A spoken word is a pattern in time, but a neuron that counts how much it received knows
little of the order. So the input layer holds the channels eight times, and :code:`Delay`, with one delay per source
neuron, lets each copy arrive 30 ms later than the one before. *When* a sound came is now *which* input is active:

.. code-block:: python

    late = torch.tensor([0.0, 30.0, 60.0]).repeat_interleave(n_channels)  # in ms
    connection = MulticompartmentConnection(
        source=x, target=ae, device="cpu",
        pipeline=[Delay("delay", late), Weight("weight", w)],
    )
    spikes = channels.repeat(1, 3)  # [steps, n_channels] -> [steps, 3 * n_channels]

**Small groups that compete.** Only neurons of the same group inhibit each other: the inhibitory weights between groups
are 0. In the network for handwritten digits also at most one neuron *of each group* spikes in a step
(:code:`DiehlAndCookNodes(one_spike=True, one_spike_groups=25)`).

**A patch of the input for each group.** The neurons of a group hear the same stretch of channels, or see the same round
patch of the image. The argument :code:`mask` of :code:`Weight` holds all other weights at 0, also while the network
learns.

Two readouts
------------

The neurons answer an example with a number of spikes each. The example turns these numbers into a class in two ways:

* **The vote** (:code:`assign_labels`, :code:`all_activity`): in training every neuron gets the label of the class it
  fired most for; then the class whose neurons fire most on average wins. Nothing but the labels is learned.
* **The linear readout** (:code:`logreg_fit`, :code:`logreg_predict`): a linear classifier on the spike counts, trained
  with the labels of the training examples.

The vote asks whether single neurons stand for a class. The linear readout asks whether the class can be read from all
neurons together. A neuron that sees one patch of an image cannot name the digit by itself, so a network can be good for
the second readout and poor for the first.

What they reach
---------------

Accuracy on the whole test part, 3,000 training examples shown once, 400 neurons: mean and, in brackets, standard
deviation over 20 seeds. Chance is 0.05 for the spoken digits (20 classes, German and English) and 0.10 for the
handwritten ones.

.. list-table::
   :header-rows: 1

   * - Network
     - Spoken, vote
     - Spoken, linear
     - Handwritten, vote
     - Handwritten, linear
   * - The example, without learning
     - 0.280 (0.028)
     - **0.831** (0.014)
     - 0.564 (0.016)
     - 0.836 (0.006)
   * - The example, with learning
     - 0.251 (0.031)
     - 0.812 (0.013)
     - 0.733 (0.011)
     - **0.922** (0.004)
   * - The usual network, with learning
     - 0.143 (0.015)
     - 0.257 (0.026)
     - 0.785 (0.015)
     - 0.878 (0.007)
   * - The usual network, without learning
     - 0.115 (0.009)
     - 0.147 (0.013)
     - 0.323 (0.011)
     - 0.503 (0.009)
   * - No network: the spike counts of the input
     -
     - 0.520 (0.010)
     -
     - 0.896 (0.003)

The bold numbers are the two networks that the script calls "the example". All differences below are paired by seed, with
a 95% interval.

* **The example is ahead on both.** Read by the linear classifier, the example is ahead of the usual network by
  0.574 ± 0.014 on spoken digits and by 0.044 ± 0.003 on handwritten digits.
* **On handwritten digits the network adds little to its input.** A linear classifier on the spike counts of the pixels
  alone reaches 0.896; the example is 0.026 ± 0.002 above it, and the usual network is below it. On spoken digits the
  example is 0.311 ± 0.007 above the counts of the channels, which say nothing about time. A linear classifier that also
  sees *when* the spikes came is a harder comparison: in an earlier trial, on the two speakers who are only in the test
  part, it reached about 0.74 (two seeds) and the network 0.83.
* **Learning is not always a gain.** It adds 0.085 ± 0.003 to the example on handwritten digits, and takes away
  0.019 ± 0.007 on spoken digits. The design for spoken digits was chosen without learning; in an earlier trial another
  network with delayed copies gained 0.02 from learning.
* **The two readouts can disagree.** On handwritten digits the linear readout puts the example ahead of the usual network
  (by 0.044 ± 0.003), and the vote puts it behind (by 0.052 ± 0.008). So say which readout a number comes from, and
  compare networks by the same one. All designs were chosen by the linear readout, none by the vote.

What these numbers do not say:

* The settings were found by random search on training data. For the spoken digits the example is the best of 600 designs
  and the usual network the best of 200, so the size of that gain favours the example.
* The usual network without learning keeps the settings that were chosen for learning. It shows what learning does to that
  network, not the best that can be had without learning.
* The accuracy on spoken digits depends on the speakers. In earlier trials the same design reached 0.63 on two speakers
  held out of the training part, and 0.83 on the two speakers who are only in the test part.
* The networks differ in more than delays, groups and patches: also in time constants, in how fast the thresholds adapt
  and in the strength of the input. The network for spoken digits also joins ten neighbouring channels into one and has
  random connections among its neurons. These rows do not tell how much each of these brings.

The two commands at the top run all five rows, on one processor core about 70 minutes for the spoken and 27 minutes for
the handwritten digits. With :code:`--rows example` they run only the example: about 5 and 11 minutes. A run of one row
needs up to 2.2 GB of memory. The single rows are in
`REPRODUCING.md <https://github.com/BindsNET/bindsnet/blob/master/REPRODUCING.md>`_.
