"""Exact minimum vertex cover for batches of graphs with up to 40 vertices.

Minimum vertex cover = N - (maximum independent set size), so each graph is
solved as a maximum independent set problem over bitmasks (one Python int
per adjacency row, one int per candidate set):

* split the graph into connected components and solve each apart;
* kernel reductions: every vertex of degree <= 1 in the remaining graph can
  be taken into the independent set (a leaf, or an isolated vertex), and a
  batch of such vertices is taken at once;
* branch on a vertex of maximum degree (out of the set first, then in), or,
  when a vertex of degree 2 has non-adjacent neighbours, branch on the two
  shapes an optimum can take there: the vertex itself, or both neighbours
  (if an optimum held neither the vertex nor both neighbours, swapping the
  at most one neighbour it holds for the vertex, or adding the vertex,
  never shrinks it);
* prune with a greedy clique cover of the remaining vertices: an
  independent set gains at most one vertex per clique, so if the cover is
  no larger than the gain still needed to beat the incumbent, prune.  The
  cover is abandoned as soon as it grows past that limit;
* memoise candidate sets already visited with at least as many vertices
  banked, and seed the incumbent with greedy maximal independent sets
  built in ascending-degree, descending-degree and natural order;
* force any vertex carrying a self-loop into the cover before solving
  the remaining graph.

Input: the only ``.in`` file in ``$MAKEFUN_INPUT_DIR`` (default ``/input``)
holding T graphs, each ``N M`` then M edge lines (duplicates allowed, they
are absorbed by the bitmask OR).  Output: one minimum-cover size per line
in the matching ``.out`` file in ``$MAKEFUN_OUTPUT_DIR`` (default
``/output``).  With no input directory present it falls back to
stdin/stdout, which is how the brief's sample is checked by hand.
"""

import os
import sys

BITS = [1 << i for i in range(40)]


def alpha_component(adj, comp):
    """Size of a maximum independent set of the induced subgraph on comp."""
    pairs = []
    p = comp
    while p:
        b = p & -p
        pairs.append((b, adj[b.bit_length() - 1]))
        p ^= b
    bit_adj = dict(pairs)

    # Greedy maximal independent sets as the first incumbent.  Trying the
    # vertices in ascending-degree, descending-degree and natural order
    # costs O(N^2) bit operations and often raises the incumbent by one,
    # which is exactly the margin the clique-cover bound prunes against.
    best = 0
    by_degree = sorted(pairs, key=lambda ba: (ba[1] & comp).bit_count())
    for ordering in (by_degree, by_degree[::-1], pairs):
        rest = comp
        gained = 0
        for b, av in ordering:
            if rest & b:
                gained += 1
                rest &= ~(av | b)
                if not rest:
                    break
        if gained > best:
            best = gained

    seen = {}

    def search(p, cur):
        nonlocal best
        while True:
            if not p:
                if cur > best:
                    best = cur
                return
            if cur + p.bit_count() <= best:
                return
            if seen.get(p, -1) >= cur:
                return
            seen[p] = cur
            # One scan: collect degree <= 1 vertices, track the maximum
            # and minimum degree vertices for branching.
            leaves = 0
            bb = bav = minb = minav = 0
            bd = -1
            mind = 99
            for b, av in pairs:
                if p & b:
                    d = (av & p).bit_count()
                    if d <= 1:
                        leaves |= b
                    if d > bd:
                        bd = d
                        bb = b
                        bav = av
                    if d < mind:
                        mind = d
                        minb = b
                        minav = av
            if leaves:
                # Take the leaves at once; the still-present check drops
                # the second end of a K2 component, the only case where
                # two leaves are adjacent.
                q = leaves
                while q:
                    b = q & -q
                    q ^= b
                    if p & b:
                        cur += 1
                        p &= ~(bit_adj[b] | b)
                continue
            # Clique-cover upper bound on the gain still possible.
            limit = best - cur
            bound = 0
            r = p
            while r:
                bound += 1
                if bound > limit:
                    break
                b = r & -r
                r ^= b
                c = r & bit_adj[b]
                while c:
                    cb = c & -c
                    r ^= cb
                    c &= bit_adj[cb]
            else:
                return  # bound <= limit: cannot beat the incumbent
            break
        if mind == 2:
            nb = minav & p
            a = nb & -nb
            b2 = nb ^ a
            if not bit_adj[a] & b2:
                # Degree-2 vertex, neighbours not adjacent: an optimum
                # holds the vertex, or both of its neighbours.
                search(p & ~(minav | minb), cur + 1)
                search(p & ~(minb | a | b2 | bit_adj[a] | bit_adj[b2]), cur + 2)
                return
        # Maximum-degree vertex: out of the set first, then in.
        search(p ^ bb, cur)
        search(p & ~(bav | bb), cur + 1)

    search(comp, 0)
    return best


def solve_graph(adj, n):
    """Minimum vertex cover size, summed over connected components."""
    # A self-loop can only be covered by its own vertex: force those
    # vertices into the cover, drop them (and their incident edges, which
    # they already cover), and solve the remaining graph as usual.
    forced = 0
    live = (1 << n) - 1
    for v in range(n):
        if adj[v] >> v & 1:
            forced += 1
            live ^= 1 << v
    if forced:
        adj = [row & live for row in adj]
    unseen = live
    alpha = 0
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nbrs = 0
            f = frontier
            while f:
                b = f & -f
                nbrs |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nbrs & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        if comp & (comp - 1) == 0 or comp.bit_count() == 2:
            alpha += 1  # isolated vertex, or a single edge
        else:
            alpha += alpha_component(adj, comp)
    return forced + live.bit_count() - alpha


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    i = 1
    out = []
    bits = BITS
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        out.append(str(solve_graph(adj, n)))
    text = "\n".join(out) + "\n"
    if name is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
