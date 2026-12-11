"""Length-prefixed binary TCP wire protocol shared by PC `hil_client.py` and RK3588 `policy_server`.

Framing (network byte order / big-endian uint32 headers, little-endian float32 action tensor):

Request (PC -> RK3588):
  [uint32 MAGIC_REQ = 0x564C4131 ('VLA1')]
  [uint32 meta_len]
  [uint32 top_jpg_len]
  [uint32 wrist_jpg_len]
  [meta_json UTF-8 bytes]
  [top_jpg bytes]
  [wrist_jpg bytes]

Response (RK3588 -> PC):
  [uint32 MAGIC_RESP = 0x564C4132 ('VLA2')]
  [uint32 resp_len]
  [uint32 actions_bytes_len]
  [resp_json UTF-8 bytes]
  [float32[chunk_size, action_dim] little-endian bytes]
"""

from __future__ import annotations

import io
import json
import socket
import struct
from typing import Any

import numpy as np
from PIL import Image

MAGIC_REQ = 0x564C4131   # 'VLA1'
MAGIC_RESP = 0x564C4132  # 'VLA2'
REQ_HDR = struct.Struct("!IIII")
RESP_HDR = struct.Struct("!III")


def configure_tcp_socket(sock: socket.socket) -> None:
  """Disables Nagle algorithm and enables TCP keepalive for low-latency HIL."""
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


def recv_exact(sock: socket.socket, n_bytes: int) -> bytes:
  """Reads exactly `n_bytes` from TCP stream or raises ConnectionError."""
  buf = bytearray(n_bytes)
  view = memoryview(buf)
  got = 0
  while got < n_bytes:
    n = sock.recv_into(view[got:], n_bytes - got)
    if n == 0:
      raise ConnectionError("Peer closed TCP connection")
    got += n
  return bytes(buf)


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
  """Encodes HxWx3 uint8 RGB ndarray to JPEG bytes."""
  buf = io.BytesIO()
  Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=0)
  return buf.getvalue()


def decode_rgb_jpeg(jpg_bytes: bytes) -> np.ndarray:
  """Decodes JPEG bytes back to HxWx3 uint8 RGB ndarray."""
  with Image.open(io.BytesIO(jpg_bytes)) as im:
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def send_request(
    sock: socket.socket,
    meta: dict[str, Any],
    top_jpg: bytes,
    wrist_jpg: bytes,
) -> None:
  meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
  header = REQ_HDR.pack(MAGIC_REQ, len(meta_bytes), len(top_jpg), len(wrist_jpg))
  sock.sendall(header + meta_bytes + top_jpg + wrist_jpg)


def recv_request(sock: socket.socket) -> tuple[dict[str, Any], bytes, bytes]:
  hdr = recv_exact(sock, REQ_HDR.size)
  magic, meta_len, top_len, wrist_len = REQ_HDR.unpack(hdr)
  if magic != MAGIC_REQ:
    raise ValueError(f"Bad request magic: 0x{magic:08x}")
  meta = json.loads(recv_exact(sock, meta_len).decode("utf-8"))
  top_jpg = recv_exact(sock, top_len)
  wrist_jpg = recv_exact(sock, wrist_len)
  return meta, top_jpg, wrist_jpg


def send_response(
    sock: socket.socket,
    resp_meta: dict[str, Any],
    actions: np.ndarray,
) -> None:
  arr = np.ascontiguousarray(actions, dtype="<f4")
  action_bytes = arr.tobytes()
  resp_bytes = json.dumps(resp_meta, separators=(",", ":")).encode("utf-8")
  header = RESP_HDR.pack(MAGIC_RESP, len(resp_bytes), len(action_bytes))
  sock.sendall(header + resp_bytes + action_bytes)


def recv_response(sock: socket.socket) -> tuple[dict[str, Any], np.ndarray]:
  hdr = recv_exact(sock, RESP_HDR.size)
  magic, resp_len, actions_len = RESP_HDR.unpack(hdr)
  if magic != MAGIC_RESP:
    raise ValueError(f"Bad response magic: 0x{magic:08x}")
  resp_meta = json.loads(recv_exact(sock, resp_len).decode("utf-8"))
  action_bytes = recv_exact(sock, actions_len)
  chunk_size = int(resp_meta["chunk_size"])
  action_dim = int(resp_meta.get("action_dim", 6))
  actions = np.frombuffer(action_bytes, dtype="<f4").reshape(chunk_size, action_dim).copy()
  return resp_meta, actions
