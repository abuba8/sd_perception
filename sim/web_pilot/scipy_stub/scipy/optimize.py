"""The one function of ``scipy.optimize`` that the tracker uses."""

import numpy as np


def linear_sum_assignment(cost):
    """Pair rows with columns at the lowest total cost (Hungarian method, O(n^3))."""
    cost = np.asarray(cost, float)
    if cost.shape[0] > cost.shape[1]:
        columns, rows = linear_sum_assignment(cost.T)
        order = np.argsort(rows)
        return rows[order], columns[order]
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    owner = np.zeros(m + 1, int)              # row paired with each column, 0 = none
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        slack, previous = np.full(m + 1, np.inf), np.zeros(m + 1, int)
        used = np.zeros(m + 1, bool)
        while owner[j0]:
            used[j0] = True
            i0 = owner[j0]
            free = ~used
            free[0] = False
            reduced = np.r_[np.inf, cost[i0 - 1] - u[i0] - v[1:]]
            better = free & (reduced < slack)
            slack[better], previous[better] = reduced[better], j0
            j1 = int(np.where(free, slack, np.inf).argmin())
            delta = slack[j1]
            u[owner[used]] += delta
            v[used] -= delta
            slack[free] -= delta
            j0 = j1
        while j0:
            owner[j0] = owner[previous[j0]]
            j0 = previous[j0]
    columns = np.flatnonzero(owner[1:])
    rows = owner[1:][columns] - 1
    order = np.argsort(rows)
    return rows[order], columns[order]
