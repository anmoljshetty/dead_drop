"""Shared grid helpers. Cells are (row, col), 1..8. Row 1 = south, N = row+1."""
import os
N = 8
DIRS = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}
MP = (1, 1)
ALWAYS_CLEAR = {(1, 1), (1, 2), (2, 1)}

def D(name):
    """Path of a data CSV. Real kit -> data/ (default); set DEAD_DROP_DATA=data_synthetic to test."""
    return os.path.join(os.environ.get("DEAD_DROP_DATA", "data"), name)

def in_grid(c): return 1 <= c[0] <= N and 1 <= c[1] <= N
def manhattan(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
def neighbours(c):
    return [(c[0]+dr, c[1]+dc) for dr, dc in DIRS.values() if in_grid((c[0]+dr, c[1]+dc))]
def within(c, d):
    return [(r, k) for r in range(1, N+1) for k in range(1, N+1) if manhattan((r, k), c) <= d]
def all_cells(): return [(r, c) for r in range(1, N+1) for c in range(1, N+1)]
def direction(a, b):
    for name, (dr, dc) in DIRS.items():
        if (a[0]+dr, a[1]+dc) == b: return name
    raise ValueError("not adjacent")
