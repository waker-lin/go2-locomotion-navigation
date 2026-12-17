"""One static occupancy memory and local waypoint guide per episode.

The original experiment used SciPy's EDT and scikit-image's geometric
shortest path. This portable version computes the same distance and edge
costs in NumPy/Python. Equal-cost paths may take different turns.
"""

import heapq
import math
from collections import deque

import numpy as np

from .geometry import obstacle_xy


def distance_field(mask):
    """Exact Euclidean distance to the nearest true cell, in grid units."""
    rows, cols = mask.shape
    occupied_rows = np.flatnonzero(mask.any(axis=1))
    if not len(occupied_rows):
        return np.full(mask.shape, np.inf)

    # Within each occupied row, find the closest occupied column. Then
    # minimize vertical + horizontal squared distance over those rows.
    columns = np.arange(cols)
    horizontal = np.empty((len(occupied_rows), cols))
    for i, row in enumerate(occupied_rows):
        dx = columns - np.flatnonzero(mask[row])[:, None]
        horizontal[i] = np.min(dx**2, axis=0)
    result = np.empty((rows, cols))
    for row in range(rows):
        vertical = (row - occupied_rows[:, None]) ** 2
        result[row] = np.min(horizontal + vertical, axis=0)
    return np.sqrt(result)


_NEIGHBORS = tuple(
    (di, dj, math.hypot(di, dj))
    for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj
)


def shortest_path(cost, start, end):
    """8-connected Dijkstra, with edge cost = length × mean endpoint cost."""
    if np.any(cost < 0) or np.isnan(cost).any():
        raise ValueError("expected nonnegative grid costs or positive infinity")
    if not np.isfinite(cost[start]) or not np.isfinite(cost[end]):
        return None
    rows, columns = cost.shape
    distance = np.full(cost.shape, np.inf)
    distance[start] = 0.0
    previous = {}
    queue = [(0.0, start)]
    while queue:
        total, here = heapq.heappop(queue)
        if total > distance[here]:
            continue
        if here == end:
            path = [end]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return np.array(path[::-1], dtype=int)
        for di, dj, length in _NEIGHBORS:
            i, j = here[0] + di, here[1] + dj
            if 0 <= i < rows and 0 <= j < columns:
                candidate = total + 0.5 * length * (cost[here] + cost[i, j])
                if candidate < distance[i, j]:
                    distance[i, j] = candidate
                    previous[i, j] = here
                    heapq.heappush(queue, (candidate, (i, j)))
    return None


def _xy(position):
    xy = np.asarray(position, dtype=float)[:2]
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("expected finite world X,Y coordinates")
    return xy.copy()


class RouteGuide:
    """Accumulate visible obstacles and select a waypoint. Units are metres."""

    def __init__(self, start, goal, lookahead=1.55):
        if not np.isfinite(lookahead) or lookahead <= 0:
            raise ValueError("lookahead must be finite and positive")
        self.goal = _xy(goal)
        self.res = 0.10
        self.origin = _xy(start) - 7.0
        self.occupied = np.zeros((151, 151), dtype=bool)
        self.last_route = None
        self.lookahead = lookahead
        self.history = deque(maxlen=22)
        self.last_reset = -50
        self.calls = self.fallbacks = self.stall_count = 0

    def cell(self, points):
        return np.rint((np.asarray(points) - self.origin) / self.res).astype(int)

    def _cost(self, clearance, start, stalled):
        cost = 1.0 + 12.0 * np.maximum(1.05 - clearance, 0.0) ** 2
        if self.last_route is not None and not stalled:
            previous = np.zeros_like(self.occupied)
            previous[tuple(self.last_route.T)] = True
            cost += 0.26 * np.minimum(distance_field(previous) * self.res, 1.0)
        cost[clearance < 0.72] = np.inf

        # Temporarily open nearby cells no closer to the obstacle than the
        # current robot centre. This lets the guide exit the inflation band.
        if not np.isfinite(cost[start]):
            i, j = np.ogrid[:cost.shape[0], :cost.shape[1]]
            distance = np.hypot(i - start[0], j - start[1]) * self.res
            escape = (
                (distance < 0.55)
                & (clearance >= clearance[start] - 0.001)
                & ~np.isfinite(cost)
            )
            cost[escape] = 4.0 + 10.0 * (0.72 - clearance[escape])
        return cost

    def update(self, xy, hits, height):
        """Return (waypoint, resample_population) for one guidance update."""
        xy = _xy(xy)
        cells = self.cell(obstacle_xy(hits, height))
        inside = ((cells >= 0) & (cells < self.occupied.shape)).all(axis=1)
        self.occupied[tuple(cells[inside].T)] = True
        self.calls += 1
        self.history.append(xy)
        stalled = bool(
            len(self.history) > 21
            and self.calls - self.last_reset > 25
            and np.linalg.norm(xy - self.history[-21]) < 0.17
            and np.linalg.norm(self.goal - xy) > 0.65
        )
        if stalled:
            self.last_reset = self.calls
            self.stall_count += 1
        if not self.occupied.any():
            return self.goal.copy(), stalled

        start = tuple(self.cell(xy).tolist())
        end = tuple(self.cell(self.goal).tolist())
        if min(*start, *end) < 0 or max(*start, *end) >= len(self.occupied):
            self.fallbacks += 1
            return self.goal.copy(), stalled
        clearance = distance_field(self.occupied) * self.res
        route = shortest_path(self._cost(clearance, start, stalled), start, end)
        if route is None:
            self.fallbacks += 1
            return self.goal.copy(), stalled
        self.last_route = route
        points = self.origin + self.res * route
        along = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        if not len(along) or along[-1] <= self.lookahead:
            return self.goal.copy(), stalled

        index = 1 + int(np.searchsorted(along, self.lookahead))
        while index > 2:
            cells = self.cell(np.linspace(xy, points[index], 32))
            if clearance[tuple(cells.T)].min() >= min(0.67, clearance[start] - 0.01):
                break
            index -= 1
        return points[index].copy(), stalled
