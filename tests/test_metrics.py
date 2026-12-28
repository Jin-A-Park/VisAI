import json

import numpy as np
import pytest
import torch
from conftest import wait_until


class GpuTensor(torch.Tensor):
  """Behaves like a CUDA tensor: .numpy() fails until .cpu() is called."""

  def numpy(self, *args, **kwargs):
    raise TypeError("can't convert cuda:0 device type tensor to numpy")

  def __array__(self, *args, **kwargs):
    raise TypeError("can't convert cuda:0 device type tensor to numpy")

  def cpu(self):
    return self.as_subclass(torch.Tensor)


def on_gpu(tensor):
  return tensor.as_subclass(GpuTensor)


@pytest.fixture
def sent(live):
  """Call a visAI function and return the message the browser received."""
  visai, browser = live

  def call(name, *args):
    before = len(browser.messages)
    getattr(visai, name)(1, 0, *args)
    wait_until(lambda: len(browser.messages) > before, timeout=3)
    return json.loads(browser.messages[before])

  return call


@pytest.mark.parametrize("shape", [(15, 20), (300, 400), (31, 47)])
def test_weight_summary_covers_every_row_and_column(sent, shape):
  for row, col in [(0, 0), (shape[0] - 1, 0), (0, shape[1] - 1), (shape[0] - 1, shape[1] - 1)]:
    weight = torch.zeros(shape)
    weight[row, col] = -9.0
    cells = sent("get_weight", weight)
    assert len(cells) == 15 * 15
    assert min(cell["value"] for cell in cells) == -9.0


def test_small_weight_is_sent_unchanged(sent):
  cells = sent("get_weight", torch.arange(6.0).reshape(2, 3))
  assert [(c["x"], c["y"], c["value"]) for c in cells] == [
    (0, 0, 0.0), (0, 1, 1.0), (0, 2, 2.0), (1, 0, 3.0), (1, 1, 4.0), (1, 2, 5.0)]


def test_accuracy_when_a_class_is_only_predicted(sent):
  predictions = np.eye(3)[[0, 1, 2]]  # class 2 never appears in the targets
  data = sent("get_acc", predictions, [0, 1, 1], predictions, [0, 1, 1])
  train = {d["class_group"]: d["value"] for d in data if d["group"] == "train_accuracy"}
  assert train == {0: 1.0, 1: 0.5}


def test_binary_accuracy_with_column_vectors(sent):
  y_hat, y = np.array([[0.9], [0.2], [0.8], [0.1]]), np.array([[1.0], [0.0], [0.0], [0.0]])
  data = sent("get_acc", y_hat, y, y_hat, y)
  valid = {d["class_group"]: d["value"] for d in data if d["group"] == "valid_accuracy"}
  assert valid == {0: pytest.approx(2 / 3), 1: 1.0}


def test_activation_accepts_a_batch(sent):
  assert len(sent("get_act", torch.zeros(4, 8))) == 32


def test_gpu_tensors(sent):
  assert len(sent("get_weight", on_gpu(torch.ones(2, 3)))) == 6
  assert len(sent("get_act", on_gpu(torch.ones(5)))) == 5
  y_hat, y = on_gpu(torch.eye(2)), on_gpu(torch.tensor([0, 1]))
  assert all(d["value"] == 1.0 for d in sent("get_acc", y_hat, y, y_hat, y))
