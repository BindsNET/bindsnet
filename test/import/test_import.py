import os
import subprocess
import sys
from pathlib import Path

import bindsnet

MESSAGE = "tc_trace of the source layer is 20"
USER = """
import torch
import bindsnet.analysis, bindsnet.conversion, bindsnet.datasets, bindsnet.encoding
import bindsnet.environment, bindsnet.evaluation, bindsnet.models, bindsnet.pipeline
from bindsnet.learning import MCC_learning
from bindsnet.network import nodes
from bindsnet.network.topology import MCC_Connection

source = nodes.Input(n=4, traces=True, traces_additive=True)
target, rule = nodes.SRM0Nodes(n=3), MCC_learning.Rmax
MCC_Connection(source, target, w=torch.rand(4, 3), nu=1e-3, update_rule=rule)
"""


def test_warnings_reach_the_user():
    """After every subpackage is imported, a warning of BindsNET is still shown. In a
    program of its own, because pytest puts the filters back for every test.

    Caught: ``warnings.filterwarnings("ignore")`` at the top of a data set module.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    env["PYTHONPATH"] = str(Path(bindsnet.__file__).parents[1])
    run = subprocess.run(
        [sys.executable, "-c", USER], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert MESSAGE in run.stderr, run.stderr
