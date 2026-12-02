"""Hungarian algorithm (raw version)"""

import numpy as np


def get_e(edges):
    """Builds an adjacency list"""
    e = {}
    for v1, v2 in edges:
        v1, v2 = list(map(int, [v1, v2]))

        e.setdefault(v1, [])
        e.setdefault(v2, [])

        e[v1].append(v2)
        e[v2].append(v1)
    return e


def dfs(v, mt, e, used):
    """Tries to find an augmenting path from row vertex v (Kuhn's algorithm)"""
    if v in used:
        return False

    used.add(v)

    for u in e.get(v, []):
        to = mt[u]

        if to == -1:
            mt[u] = v
            return True

        if dfs(to, mt, e, used):
            mt[u] = v
            return True
    return False


def main():
    """Main function (user-friendly)"""
    n = int(input("matrix size (n x n), n:\t"))
    m = []

    print("[enter row by row, elements separated by space]")

    for _ in range(n):
        row = list(map(int, input("\t").strip().split()))
        m.append(row)

    m = np.array(m)

    a = np.copy(m)
    a = a - np.reshape(np.min(a, axis=1), shape=(n, 1))
    a = a - np.reshape(np.min(a, axis=0), shape=(1, n))

    mt = {i + n: -1 for i in range(n)}
    pairo = 0

    while True:

        edges = np.argwhere(np.isclose(a, 0))
        edges = edges + (0, n)

        e = get_e(edges)

        matched_rows = set(mt.values())
        for v_i in range(n):
            if v_i not in matched_rows:
                pairo += dfs(v_i, mt, e, set())

        if pairo == n:
            break

        matched_rows = set(mt.values())
        free_v = [i for i in range(n) if i not in matched_rows]

        v_visited = set(free_v)
        u_visited = set()
        stack = list(free_v)

        while stack:
            v_curr = stack.pop()

            for p in np.argwhere(np.isclose(a[v_curr], 0)).ravel():
                u_curr = int(p) + n

                if u_curr not in u_visited:
                    u_visited.add(u_curr)
                    v_next = mt[u_curr]

                    if v_next != -1 and v_next not in v_visited:
                        v_visited.add(v_next)
                        stack.append(v_next)

        u_visited = {u - n for u in u_visited}

        not_covered = [
            a[i, j]
            for i in range(n)
            for j in range(n)
            if i in v_visited and j not in u_visited
        ]

        min_val = min(not_covered)

        rows = list(v_visited)
        a[rows, :] -= min_val

        cols = list(u_visited)
        a[:, cols] += min_val

    total = 0

    for u, v in mt.items():
        u -= n
        total += m[v, u]
    total = int(total)

    print(total)


if __name__ == "__main__":
    main()
