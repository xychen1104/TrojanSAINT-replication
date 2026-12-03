from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


OUTPUT_PINS = {"Y", "Z", "ZN", "Q", "QN", "QB", "CO", "COUT", "SO", "S"}
INSTANCE_RE = re.compile(r"^\s*([A-Za-z][\w$]*)\s+(\\?[^\s(]+)\s*\((.*)\)\s*;\s*$", re.S)
PORT_RE = re.compile(r"\.([A-Za-z][\w$]*)\s*\(\s*([^()]+?)\s*\)")


@dataclass
class CircuitGraph:
    name: str
    instances: list[str]
    gate_types: list[str]
    labels: np.ndarray
    adjacency: list[np.ndarray]
    features: np.ndarray | None = None


def _statements(text: str) -> list[str]:
    text = re.sub(r"//.*", "", text)
    return [part.strip() + ";" for part in text.split(";") if part.strip()]


def _gate_family(cell: str) -> str:
    family = re.split(r"X\d|BWP|_RS", cell.upper(), maxsplit=1)[0]
    return re.sub(r"\d+$", "", family)


def parse_netlist(path: str | Path) -> tuple[CircuitGraph, set[str]]:
    path = Path(path)
    records: list[tuple[str, str, list[tuple[str, str]]]] = []
    primary_inputs: set[str] = set()
    primary_outputs: set[str] = set()
    for stmt in _statements(path.read_text(encoding="utf-8", errors="ignore")):
        flat = " ".join(stmt.split())
        if flat.startswith("input ") or flat.startswith("output "):
            target = primary_inputs if flat.startswith("input ") else primary_outputs
            body = re.sub(r"^(input|output)\s+", "", flat).rstrip(";")
            width = re.search(r"\[(\d+)\s*:\s*(\d+)\]", body)
            body = re.sub(r"\[[^]]+\]", "", body)
            for raw in body.split(","):
                name = raw.strip()
                if not name:
                    continue
                if width:
                    hi, lo = map(int, width.groups())
                    target.update(f"{name}[{i}]" for i in range(min(lo, hi), max(lo, hi) + 1))
                target.add(name)
            continue
        if flat.startswith(("module ", "wire ", "assign ", "endmodule", "`")):
            continue
        match = INSTANCE_RE.match(flat)
        if not match:
            continue
        cell, inst, ports_blob = match.groups()
        ports = [(pin.upper(), net.strip()) for pin, net in PORT_RE.findall(ports_blob)]
        if ports:
            records.append((cell, inst.lstrip("\\"), ports))

    drivers: dict[str, int] = {}
    consumers: dict[str, list[int]] = {}
    for idx, (_, _, ports) in enumerate(records):
        for pin, net in ports:
            if pin in OUTPUT_PINS:
                drivers[net] = idx
            else:
                consumers.setdefault(net, []).append(idx)

    neighbors = [set() for _ in records]
    for net, src in drivers.items():
        for dst in consumers.get(net, []):
            if src != dst:
                neighbors[src].add(dst)
                neighbors[dst].add(src)
    graph = CircuitGraph(
        name=path.stem,
        instances=[r[1] for r in records],
        gate_types=[_gate_family(r[0]) for r in records],
        labels=np.array([int("trojan" in r[1].lower()) for r in records], dtype=np.int8),
        adjacency=[np.fromiter(sorted(n), dtype=np.int32) for n in neighbors],
    )
    graph._primary_input_nodes = {i for net in primary_inputs for i in consumers.get(net, [])}
    graph._primary_output_nodes = {drivers[net] for net in primary_outputs if net in drivers}
    return graph, set(graph.gate_types)


def _distances(adjacency: list[np.ndarray], starts: set[int]) -> np.ndarray:
    dist = np.full(len(adjacency), -1, dtype=np.float32)
    queue = deque(starts)
    for node in starts:
        dist[node] = 0
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if dist[nxt] < 0:
                dist[nxt] = dist[node] + 1
                queue.append(int(nxt))
    if np.any(dist < 0):
        fill = float(dist.max() + 1) if np.any(dist >= 0) else 0.0
        dist[dist < 0] = fill
    return dist


def featurize(graphs: list[CircuitGraph]) -> list[str]:
    vocabulary = sorted({gate for graph in graphs for gate in graph.gate_types})
    lookup = {gate: i for i, gate in enumerate(vocabulary)}
    for graph in graphs:
        n = len(graph.instances)
        x = np.zeros((n, len(vocabulary) + 4), dtype=np.float32)
        x[np.arange(n), [lookup[g] for g in graph.gate_types]] = 1
        degree = np.array([len(v) for v in graph.adjacency], dtype=np.float32)
        x[:, -4] = np.minimum(degree, 20) / 20.0
        x[:, -3] = np.array([sum(1 for nb in graph.adjacency[i] if nb < i) for i in range(n)]) / 10.0
        x[:, -2] = _distances(graph.adjacency, graph._primary_input_nodes) / 10.0
        x[:, -1] = _distances(graph.adjacency, graph._primary_output_nodes) / 10.0
        graph.features = x
    return vocabulary


def load_directory(directory: str | Path) -> list[CircuitGraph]:
    parsed = [parse_netlist(path)[0] for path in sorted(Path(directory).glob("*.v"))]
    if not parsed:
        raise FileNotFoundError(f"No .v netlists found in {directory}")
    featurize(parsed)
    return parsed
