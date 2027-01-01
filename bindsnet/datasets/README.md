BindsNET supplies datasets in several different formats that all base on
the `torch.utils.data.Dataset`

# torchvision datasets

Wrappers around all `torchvision.datasets` are provided. This wrapper
(found in `torchvision_wrapper.py`) adds two arguments for encoding the
image and label.

## Tested

- CIFAR10
- CIFAR100
- MNIST
- EMNIST
- KMNIST
- FashionMNIST
- STL10
- SVHN

## Not tested

- Cityscapes
- CocoCaptions
- CocoDetection
- DatasetFolder
- FakeData
- Flickr30k
- Flickr8k
- ImageFolder
- LSUN
- LSUNClass
- Omniglot
- PhotoTour
- SEMEION
- SBU
- VOCDetection
- VOCSegmentation

# SpokenMNIST

File: `spoken_mnist.py`
URL: https://github.com/Jakobovski/free-spoken-digit-dataset

# SHD

File: `shd.py`
URL: https://zenkelab.org/datasets/shd/

The Spiking Heidelberg Digits (Cramer et al. 2020): spoken digits in English and German, 20
classes, as spikes on 700 channels. They are spikes already, so no encoder is needed. Reading
them needs `h5py` (`pip install h5py`).

```python
from bindsnet.datasets import SHD, DataLoader

digits = SHD("data/SHD", train=True, download=True, dt=1.0)
for batch in DataLoader(digits, batch_size=32, shuffle=True):
    network.run({"X": batch["spikes"]}, time=digits.time)  # [steps, batch, 700]
    labels = batch["label"]  # [batch], 0 to 19
    network.reset_state_variables()
```
