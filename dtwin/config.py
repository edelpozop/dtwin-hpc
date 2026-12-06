"""Paths and global constants of the Digital Twin.

Every path can be overridden with an environment variable:
  SIMGRID_ROOT   SimGrid installation (default /opt/simgrid-4.1)
  DTWIN_BUILD    directory with the MPI binaries built with smpicxx
  DTWIN_TOOLS    directory with the S4U tools (route_matrix)
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SIMGRID_ROOT = Path(os.environ.get("SIMGRID_ROOT", "/opt/simgrid-4.1"))
SMPIRUN = SIMGRID_ROOT / "bin" / "smpirun"
REPLAY_BIN = SIMGRID_ROOT / "lib" / "simgrid" / "smpireplaymain"

BUILD_DIR = Path(os.environ.get("DTWIN_BUILD", PROJECT_ROOT / "build"))
TOOLS_DIR = Path(os.environ.get("DTWIN_TOOLS", PROJECT_ROOT / "build-tools"))
ROUTE_MATRIX = TOOLS_DIR / "route_matrix"
# Replayer with different network factors inside / between hosts (tools/dtwin_replay.cpp)
DTWIN_REPLAY = TOOLS_DIR / "dtwin_replay"


def app_binary(name: str) -> Path:
    """Path to the binary of a compiled MPI app (apps/ or src/)."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    p = BUILD_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"{p} does not exist. Did you run `make`?")
    return p


def check_simgrid() -> None:
    for p in (SMPIRUN, REPLAY_BIN):
        if not p.exists():
            raise FileNotFoundError(f"{p} no encontrado. Ajusta SIMGRID_ROOT (actual: {SIMGRID_ROOT}).")
