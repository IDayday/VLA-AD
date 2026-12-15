"""Reuse the native CoC policy for the frozen-model follow-up benchmarks."""

import importlib.util
import sys

from prepare_annotations import B4, STAGE


EARLY = B4 / "selection/early_test"


def load_module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_agent():
    return load_module("frozen_navtest_native_agent", STAGE / "native-navtest/code/generation.py")


def load_legacy_actor(name, source):
    sys.modules["generation"] = load_module("generation", B4 / "selection/code/generation.py")
    return load_module(name, source)
