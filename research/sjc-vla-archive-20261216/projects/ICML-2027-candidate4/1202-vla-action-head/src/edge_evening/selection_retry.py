"""Recover the frozen evening export's missing checksum import."""

import argparse
import hashlib

import torch

import selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("TEST", "NAVHARD"))
    args = parser.parse_args()
    selection.hashlib = hashlib
    torch.set_num_threads(3)
    selection.export(args.split)
