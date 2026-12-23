"""Made ``pickled_0_3_5.pt.xz``, which ``test_shape_dense.py`` reads. Run it on the code
of the release, never on newer code:

    git worktree add <folder> 0.3.5
    PYTHONPATH=<folder> python test/network/pickled_0_3_5.py test/network/pickled_0_3_5.pt.xz
"""

import io
import lzma
import sys

import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection

BEFORE, AFTER = 30, 30


def rand(*shape, seed):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def network(*pipeline):
    net = Network(dt=1.0)
    net.add_layer(Input(n=20, traces=True), "a")
    net.add_layer(LIFNodes(n=8, traces=True), "b")
    conn = MulticompartmentConnection(
        net.layers["a"], net.layers["b"], device="cpu", pipeline=list(pipeline)
    )
    net.add_connection(conn, "a", "b")
    return net


def weight(rule=None, **kw):
    kw = {**kw, "learning_rule": rule, "nu": (1e-2, 2e-2)} if rule else kw
    return tf.Weight("w", rand(20, 8, seed=1), range=[0, 1], **kw)


def main(path):
    if hasattr(MulticompartmentConnection, "pre"):
        sys.exit("this is not the code of 0.3.5")
    networks = {
        "PostPre": network(weight(M.PostPre, norm=5.0)),
        "PostPre sparse": network(weight(M.PostPre, sparse=True)),
        "MSTDP": network(weight(M.MSTDP)),
        "MSTDP mean": network(weight(M.MSTDP, reduction=torch.mean)),
        "MSTDP averaged": network(weight(M.MSTDP, average_update=4)),
        "MSTDPET": network(weight(M.MSTDPET)),
        "MSTDPET averaged": network(weight(M.MSTDPET, average_update=4)),
        "MSTDPET sparse": network(weight(M.MSTDPET, sparse=True)),
        "no rule": network(
            weight(),
            tf.Mask("m", rand(20, 8, seed=1) > 0.2),
            tf.Bias("b", 0.01 * rand(20, 8, seed=2)),
        ),
    }
    x = rand(BEFORE + AFTER, 1, 20, seed=3) < 0.3
    file = {"x": x[BEFORE:].clone(), "networks": {}}
    for name, net in networks.items():
        kw = {"reward": 0.7} if name.startswith("MSTDP") else {}
        net.run({"a": x[:BEFORE].clone()}, BEFORE, **kw)
        # The kept product of the features goes into the file too.
        net.connections[("a", "b")].compute(x[0])
        buffer = io.BytesIO()
        torch.save(net, buffer)
        s, v = [], []
        for t in range(BEFORE, BEFORE + AFTER):
            net.run({"a": x[t : t + 1].clone()}, 1, **kw)
            s.append(net.layers["b"].s.clone())
            v.append(net.layers["b"].v.clone())
        w = net.connections[("a", "b")].pipeline[0].value.to_dense().clone()
        file["networks"][name] = {
            "pickle": torch.tensor(list(buffer.getvalue()), dtype=torch.uint8),
            "s": torch.stack(s),
            "v": torch.stack(v),
            "w": w,
        }
    buffer = io.BytesIO()
    torch.save(file, buffer)
    with lzma.open(path, "wb") as f:
        f.write(buffer.getvalue())


if __name__ == "__main__":
    main(sys.argv[1])
