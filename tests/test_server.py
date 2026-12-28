import json
import os
import subprocess
import sys
import socket
import time

import pytest
from conftest import ROOT, Browser, wait_until
from fastapi.testclient import TestClient


def test_dashboard_opens(visai):
  client = TestClient(visai.app, raise_server_exceptions=False)
  response = client.get("/")
  assert response.status_code == 200
  assert "start_button" in response.text


def test_import_works_from_another_directory(tmp_path):
  result = subprocess.run(
    [sys.executable, "-B", "-c", "import visAI"],
    cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
  )
  assert result.returncode == 0, result.stderr


def test_reporting_does_not_slow_training(live):
  visai, browser = live
  start = time.perf_counter()
  for epoch in range(20):
    visai.get_loss(20, epoch, 1.0, 1.0)
  per_call = (time.perf_counter() - start) / 20
  print(f"wait per call: {per_call * 1000:.3f} ms")
  wait_until(lambda: len(browser.epochs()) == 20)
  assert per_call < 0.01


def test_resume_catches_up(live):
  visai, browser = live
  browser.click("Training stopped")
  for epoch in range(20):
    visai.get_loss(40, epoch, 1.0, 1.0)
  time.sleep(0.3)
  assert browser.epochs() == []
  browser.click("Training resumed")
  for epoch in range(20, 40):
    visai.get_loss(40, epoch, 1.0, 1.0)
  time.sleep(0.5)
  shown = browser.epochs()
  print(f"training at epoch 39, dashboard at epoch {shown[-1]}")
  assert shown == list(range(40))


def test_reopened_tab_receives_what_was_missed(live):
  visai, browser = live
  browser.close()
  time.sleep(0.3)
  for epoch in range(3):
    visai.get_loss(3, epoch, 1.0, 1.0)
  reopened = Browser(browser.port)
  visai.get_loss(4, 3, 1.0, 1.0)
  time.sleep(0.5)
  assert reopened.epochs() == [0, 1, 2, 3]
  reopened.close()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_connect_reports_a_busy_port(visai):
  with socket.socket() as busy:
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    with pytest.raises(RuntimeError, match="already in use"):
      visai.connect("127.0.0.1", busy.getsockname()[1])


def test_disconnect_delivers_everything_first(live):
  visai, browser = live
  browser.click("Training stopped")
  for epoch in range(50):
    visai.get_loss(50, epoch, 1.0, 1.0)
  visai.disconnect()
  browser.reader.join(timeout=10)
  assert browser.epochs() == list(range(50))


def test_diverged_loss_is_sent_as_valid_json(live):
  visai, browser = live
  visai.get_loss(1, 0, float("nan"), float("inf"))
  wait_until(lambda: browser.messages)

  def reject(constant):
    raise ValueError(f"{constant} is not JSON a browser can parse")

  message = json.loads(browser.messages[0], parse_constant=reject)
  assert [d["value"] for d in message] == [None, None]
