"""Run each example end to end on small data, recording what it reports."""
import runpy
import sys
import types

import pytest
import torch
from conftest import ROOT


@pytest.fixture
def reports(monkeypatch):
  calls = {}
  fake = types.ModuleType("visAI")
  for name in ("connect", "disconnect", "get_log", "get_loss", "get_acc", "get_weight", "get_act", "get_gradnorm"):
    fake.__dict__[name] = lambda *args, _name=name: calls.setdefault(_name, []).append(args)
  monkeypatch.setitem(sys.modules, "visAI", fake)
  return calls


def test_mnist_validates_each_epoch_separately(monkeypatch, reports):
  class SmallMNIST:
    def __init__(self, *args, **kwargs):
      self.data = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8)
      self.targets = torch.arange(100) % 10

  torchvision = pytest.importorskip("torchvision")
  monkeypatch.setattr(torchvision.datasets, "MNIST", SmallMNIST)
  runpy.run_path(str(ROOT / "Mnist.py"))
  valid_sizes = [len(args[4]) for args in reports["get_acc"]]
  assert valid_sizes == [20] * 100
  assert len(reports["disconnect"]) == 1


def test_breast_cancer_example_finishes(reports):
  runpy.run_path(str(ROOT / "AI_model_BC.py"))
  assert len(reports["get_loss"]) == len(reports["get_acc"]) > 1
  assert len(reports["disconnect"]) == 1
