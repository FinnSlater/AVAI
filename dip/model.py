# The DIP network, rebuilt from the lab's skip() with the same channel count at every scale.

import torch
import torch.nn as nn


# Runs every branch on the same input and stacks the outputs along channels, like the lab's Concat.
class Concat(nn.Module):
    def __init__(self, *branches):
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        assert len({o.shape[-2:] for o in outs}) == 1, "input height/width must be a multiple of 2**num_scales"
        return torch.cat(outs, 1)


def conv(cin, cout, k, stride=1):
    # Reflection padding keeps the size, so only strided convolutions shrink it, as in the lab.
    pad = (k - 1) // 2
    return nn.Sequential(*([nn.ReflectionPad2d(pad)] if pad else []), nn.Conv2d(cin, cout, k, stride))


def bn(c):
    return nn.BatchNorm2d(c)


def act():
    return nn.LeakyReLU(0.2, inplace=True)


# Lab skip(). Each scale has a thin skip branch and a deeper branch that downsamples, recurses, and upsamples.
def skip(input_depth=32, n_channels=3, channels=128, skip_channels=4, num_scales=5):
    model = nn.Sequential()
    model_tmp = model  # The Sequential being filled for the current scale.
    depth = input_depth

    for i in range(num_scales):
        skip_branch, deeper = nn.Sequential(), nn.Sequential()
        model_tmp.append(Concat(skip_branch, deeper))
        model_tmp.append(bn(skip_channels + channels))

        skip_branch.extend([conv(depth, skip_channels, 1), bn(skip_channels), act()])

        deeper.extend([conv(depth, channels, 3, stride=2), bn(channels), act(),
                       conv(channels, channels, 3), bn(channels), act()])
        deeper_main = nn.Sequential()  # The next scale goes in here.
        if i < num_scales - 1:
            deeper.append(deeper_main)
        deeper.append(nn.Upsample(scale_factor=2, mode="bilinear"))

        model_tmp.extend([conv(skip_channels + channels, channels, 3), bn(channels), act(),
                          conv(channels, channels, 1), bn(channels), act()])
        depth = channels
        model_tmp = deeper_main

    model.extend([conv(channels, n_channels, 1), nn.Sigmoid()])
    return model
