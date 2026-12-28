import importlib
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
from websockets.sync.client import connect as ws_connect

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def wait_until(condition, timeout=10):
  deadline = time.monotonic() + timeout
  while not condition():
    if time.monotonic() > deadline:
      raise TimeoutError("condition not met in time")
    time.sleep(0.02)


def pick_port():
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


class Browser:
  """Stands in for the dashboard: clicks buttons and records what arrives."""

  def __init__(self, port):
    self.port = port
    self.messages = []
    self.ws = ws_connect(f"ws://127.0.0.1:{port}/ws")
    self.reader = threading.Thread(target=self._read, daemon=True)
    self.reader.start()

  def _read(self):
    try:
      for text in self.ws:
        self.messages.append(text)
    except Exception:
      pass

  def click(self, message):
    self.ws.send(message)
    time.sleep(0.1)

  def close(self):
    self.ws.close()

  def epochs(self):
    return [m[0]["epoch"] for m in map(json.loads, self.messages) if "loss_group" in m[0]]


@pytest.fixture
def visai(monkeypatch):
  """A fresh visAI module whose browser window is never really opened."""
  monkeypatch.chdir(ROOT)
  sys.modules.pop("visAI", None)
  module = importlib.import_module("visAI")
  monkeypatch.setattr(module.webbrowser, "open", lambda url: True)
  return module


@pytest.fixture
def live(visai):
  """visAI running for real on a free port, with Start already clicked."""
  port = pick_port()
  training = threading.Thread(target=visai.connect, args=("127.0.0.1", port), daemon=True)
  training.start()
  wait_until(lambda: visai.server is not None and visai.server.started)
  browser = Browser(port)
  browser.click("Training started")
  training.join(timeout=10)
  assert not training.is_alive()
  yield visai, browser
  browser.close()
  visai.disconnect()
  assert not visai.server_thread.is_alive()
