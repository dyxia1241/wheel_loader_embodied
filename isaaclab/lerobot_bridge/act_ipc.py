"""Small local-only IPC protocol for isolated ACT and Isaac environments."""

from __future__ import annotations

import pickle
import socket
import struct
from typing import Any


MAX_PACKET_BYTES = 2 * 1024 * 1024
_HEADER = struct.Struct("!Q")


def _receive_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise EOFError("ACT IPC connection closed mid-packet.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(connection: socket.socket, value: dict[str, Any]) -> None:
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > MAX_PACKET_BYTES:
        raise ValueError(f"ACT IPC packet is too large: {len(payload)} bytes.")
    connection.sendall(_HEADER.pack(len(payload)) + payload)


def receive_message(connection: socket.socket) -> dict[str, Any]:
    size = _HEADER.unpack(_receive_exact(connection, _HEADER.size))[0]
    if size < 1 or size > MAX_PACKET_BYTES:
        raise ValueError(f"Invalid ACT IPC packet size: {size} bytes.")
    value = pickle.loads(_receive_exact(connection, size))
    if not isinstance(value, dict):
        raise TypeError("ACT IPC messages must be dictionaries.")
    return value


def request(connection: socket.socket, value: dict[str, Any]) -> dict[str, Any]:
    send_message(connection, value)
    response = receive_message(connection)
    if response.get("status") == "error":
        raise RuntimeError(f"ACT policy server error: {response.get('error')}")
    return response


__all__ = ["MAX_PACKET_BYTES", "receive_message", "request", "send_message"]
