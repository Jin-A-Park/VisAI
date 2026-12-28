from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn, asyncio, threading, webbrowser, json, math, time
from collections import deque
from pathlib import Path
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent

web_client: WebSocket | None = None
start_training_event = threading.Event()
server = None
server_thread = None

resume_flag = True
pending: deque = deque()  # messages the dashboard has not received yet, oldest first
loop = None
wake = None  # asyncio.Event that tells the sender to look at `pending` again

app = FastAPI()
app.mount('/static', StaticFiles(directory=BASE_DIR / 'static'), name="static")

#----------http----------
@app.get('/')
async def root():
  return FileResponse(BASE_DIR / 'index.html')

#----------websocket & connection----------
def publish(data):
  """Queue a message and return at once. The server thread does the sending."""
  pending.append(json.dumps(data, allow_nan=False))
  wake_sender()

def wake_sender():
  if loop is not None and not loop.is_closed(): loop.call_soon_threadsafe(wake.set)

async def send_pending(websocket, wake):
  try:
    while True:
      await wake.wait()
      wake.clear()
      while pending and resume_flag and web_client is websocket:
        await websocket.send_text(pending[0])
        pending.popleft()  # only after sending, so a closed tab loses nothing queued
  except (WebSocketDisconnect, RuntimeError): pass  # tab closed while sending

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
  global web_client, resume_flag, loop, wake
  await websocket.accept()
  loop, wake = asyncio.get_running_loop(), asyncio.Event()
  web_client = websocket
  resume_flag = True  # a newly opened page has no Stop in effect
  wake.set()
  sender = asyncio.create_task(send_pending(websocket, wake))
  try:
    while True:
      data = await websocket.receive_text()
      print(f"Server received: {data}")
      if data == 'Training started': start_training_event.set()
      elif data == "Training stopped": resume_flag = False
      elif data == "Training resumed":
        resume_flag = True
        wake.set()
  except WebSocketDisconnect: print("Web client disconnected")
  finally:
    sender.cancel()
    if web_client is websocket: web_client = None

def open_browser(host, port):
  webbrowser.open(f"http://{host}:{port}")

def start_server(host: str, port: int):
  global server
  threading.Timer(1, open_browser, args=(host, port)).start()
  server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
  server.run()

def connect(host: str, port: int = 8000):
  global server_thread
  start_training_event.clear()
  server_thread = threading.Thread(target=start_server, args=(host, port))
  server_thread.start()
  while not start_training_event.wait(0.2): #학습 시작 신호 -> 나머지 코드 실행
    if not server_thread.is_alive(): raise RuntimeError(f"visAI could not start on {host}:{port}. Is the port already in use?")

def disconnect(timeout: float = 10):
  """Deliver everything still queued, even if the dashboard is paused, then stop the server."""
  global resume_flag
  if server is None: return
  resume_flag = True
  wake_sender()
  deadline = time.monotonic() + timeout
  while pending and web_client is not None and time.monotonic() < deadline: time.sleep(0.02)
  server.should_exit = True
  server_thread.join(timeout)

#----------API----------
def to_numpy(values):
  if isinstance(values, torch.Tensor): return values.detach().cpu().numpy()
  return np.asarray(values)

def to_number(value):
  """NaN and infinity are not valid JSON, so a diverged value is sent as null."""
  value = float(value)
  return value if math.isfinite(value) else None

def get_loss(n_epochs, i, train_loss, valid_loss):
  publish([
    {'loss_group': group, 'total_epoch': n_epochs, 'epoch': i, 'value': to_number(value)}
    for group, value in (('training_loss', train_loss), ('valid_loss', valid_loss))
  ])

def class_accuracy(y_hat, target):
  """Share of each target class that was predicted correctly."""
  y_hat, target = to_numpy(y_hat), to_numpy(target)
  if y_hat.shape[0] != target.shape[0]: raise ValueError(f"Shape mismatch: y_hat has {y_hat.shape[0]} samples, target has {target.shape[0]} samples")

  if y_hat.ndim > 1 and y_hat.shape[1] > 1: predicted = np.argmax(y_hat, axis=1)
  else: predicted = (y_hat >= 0.5).astype(int).ravel()
  target = target.ravel()
  return {int(c): float(np.mean(predicted[target == c] == c)) for c in np.unique(target)}

def get_acc(n_epochs, epoch, y_hat_train, target_train, y_hat_valid, target_valid):
  publish([
    {'class_group': c, 'total_epoch': n_epochs, 'epoch': epoch, 'group': group, 'value': accuracy}
    for group, y_hat, target in (('train_accuracy', y_hat_train, target_train), ('valid_accuracy', y_hat_valid, target_valid))
    for c, accuracy in class_accuracy(y_hat, target).items()
  ])

def summarize_weights(weights, size=15):
  """Shrink to size x size, keeping the largest-magnitude weight of each block."""
  rows, cols = weights.shape
  if rows < size or cols < size: return weights
  # Uneven block edges, so the last rows and columns are not dropped.
  row_edges = np.arange(size + 1) * rows // size
  col_edges = np.arange(size + 1) * cols // size
  summary = np.zeros((size, size))
  for i in range(size):
    for j in range(size):
      block = weights[row_edges[i]:row_edges[i + 1], col_edges[j]:col_edges[j + 1]]
      summary[i, j] = block.flat[np.abs(block).argmax()]
  return summary

def get_weight(n_epochs, epoch, weights):
  summary = summarize_weights(to_numpy(weights))
  publish([
    {'weight_group': 'weight', 'total_epoch': n_epochs, 'epoch': epoch, 'x': i, 'y': j, 'value': to_number(value)}
    for (i, j), value in np.ndenumerate(summary)
  ])

def get_act(n_epochs, epoch, activation_output):
  publish([
    {'activation_group': 'activation', 'total_epoch': n_epochs, 'epoch': epoch, 'activation_value': to_number(value)}
    for value in to_numpy(activation_output).ravel()
  ])

def get_gradnorm(n_epochs, epoch, grad_norm):
  publish([{'grad_norm_group': 'grad_norm', 'total_epoch': n_epochs, 'epoch': epoch, 'gradient_norm_value': to_number(grad_norm)}])

def get_log(message):
  publish([{'log_group': 'log', 'log_message': message}])
