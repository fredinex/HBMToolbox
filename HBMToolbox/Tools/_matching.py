"""Which node of one surface patch belongs to which of another: two patches of the same
layout -- the same quads and triangles in the same neighbourhood, whatever their shape,
size and numbering."""

from __future__ import annotations

import numpy as np


def matched(one, two, faces_one, faces_two) -> np.ndarray:
    """For every point of ``one`` the index of its partner in ``two``.

    ``faces_...`` are ``(m, 4)``, a triangle with its last node repeated, one connected
    patch each, wound so that they face each other. Of the ways to lay one on the other (a
    rectangle has several) the one with the least twist is taken: ``one`` turned so that it
    faces ``two``, then compared.
    ``ValueError`` when there is none.
    """
    a, b = _Patch(faces_one, len(one)), _Patch(faces_two, len(two))
    if (len(a.loops), len(one)) != (len(b.loops), len(two)):
        raise ValueError(f"the patches differ: {len(a.loops)} faces and {len(one)} nodes against "
                         f"{len(b.loops)} and {len(two)}")
    facing = _turned(normal(one, faces_one), -normal(two, faces_two),
                     two.mean(axis=0) - one.mean(axis=0))
    there = (one - one.mean(axis=0)) @ facing.T
    goal = two - two.mean(axis=0)
    # Start at the face with the rarest surroundings: a corner of the patch, if it has one.
    signs = [a.sign(f) for f in range(len(a.loops))]
    counts = {s: signs.count(s) for s in set(signs)}
    first = min(range(len(signs)), key=lambda f: counts[signs[f]])
    # What that face alone is off is the least the whole can be: the likeliest place first,
    # and none that cannot win any more. Facing each other, the two run round opposite ways.
    starts = []
    for face in (f for f in range(len(b.loops)) if b.sign(f) == signs[first]):
        loop = b.loops[face]
        for shift in range(len(loop)):
            onto = [loop[(shift - k) % len(loop)] for k in range(len(loop))]
            off = float(((there[a.loops[first]] - goal[onto]) ** 2).sum())
            starts.append((off, face, shift))
    best, cost = None, np.inf
    for least, face, shift in sorted(starts):
        if least >= cost:
            break
        found = _laid(a, b, first, face, shift)
        if found is not None:
            off = float(((there - goal[found]) ** 2).sum())
            if off < cost:
                best, cost = found, off
    if best is None:
        raise ValueError("the patches have as many faces but another layout: no node of one "
                         "has a partner in the other")
    return best


def normal(points, faces) -> np.ndarray:
    """The unit normal of a patch, its faces' by area."""
    p = points[faces]
    tri = faces[:, 2] == faces[:, 3]
    total = (np.cross(p[~tri, 2] - p[~tri, 0], p[~tri, 3] - p[~tri, 1]).sum(axis=0)
             + np.cross(p[tri, 1] - p[tri, 0], p[tri, 2] - p[tri, 0]).sum(axis=0))
    size = float(np.linalg.norm(total))
    if size <= 1e-6 * float(np.ptp(points, axis=0).max(initial=0.0)) ** 2:
        raise ValueError("a patch that closes on itself has no side to leave from")
    return total / size


class _Patch:
    def __init__(self, faces, n: int) -> None:
        self.loops = [list(dict.fromkeys(f)) for f in np.asarray(faces).tolist()]
        self.beside: dict = {}                      # edge -> the faces on it
        self.degree = np.zeros(n, dtype=int)
        for f, loop in enumerate(self.loops):
            for u, v in zip(loop, loop[1:] + loop[:1], strict=True):
                self.beside.setdefault(frozenset((u, v)), []).append(f)
        if any(len(f) > 2 for f in self.beside.values()):
            raise ValueError("three faces of a patch meet at one edge")
        for edge in self.beside:
            self.degree[list(edge)] += 1

    def sign(self, f: int) -> tuple:
        """What a face looks like from its nodes' numbers of edges, and free sides."""
        loop = self.loops[f]
        free = sum(len(self.beside[frozenset(e)]) == 1
                   for e in zip(loop, loop[1:] + loop[:1], strict=True))
        return len(loop), free, tuple(sorted(self.degree[loop].tolist()))


def _laid(a: _Patch, b: _Patch, first: int, face: int, shift: int):
    """``b``'s node for each of ``a``'s when face ``first`` lies on ``face``, its first corner
    on corner ``shift``, going round it the other way; None where the two do not fit."""
    to: dict = {}
    todo, done = [(first, face, shift)], {first: face}
    while todo:
        f, g, at = todo.pop()
        here, there = a.loops[f], b.loops[g]
        if len(here) != len(there):
            return None
        for k, node in enumerate(here):
            other = there[(at - k) % len(there)]
            if to.setdefault(node, other) != other:
                return None
        for u, v in zip(here, here[1:] + here[:1], strict=True):
            next_a = [x for x in a.beside[frozenset((u, v))] if x != f]
            next_b = [x for x in b.beside.get(frozenset((to[u], to[v])), ()) if x != g]
            if len(next_a) != len(next_b):
                return None
            for x, y in zip(next_a, next_b, strict=True):
                if x in done:
                    if done[x] != y:
                        return None
                    continue
                done[x] = y
                # where x's first corner lands: its corner u lands on to[u]
                todo.append((x, y, (b.loops[y].index(to[u]) + a.loops[x].index(u))
                             % len(b.loops[y])))
    if len(done) != len(a.loops):
        raise ValueError("the patch is in several pieces: bridge them one by one")
    if len(set(to.values())) != len(a.degree) or len(to) != len(a.degree):
        return None
    return np.array([to[i] for i in range(len(a.degree))])


def _turned(u, v, way) -> np.ndarray:
    """The rotation that takes unit vector ``u`` to ``v``, for a path that leaves along ``u``,
    goes ``way`` and arrives along ``v``."""
    half = np.eye(3)
    if float(u @ v) < -0.5:
        # Nearly a half turn, and about what is not in u and v: the path turns in the plane
        # of u and the way. Half round in it, and the little that is left.
        w = np.cross(u, way)
        if np.linalg.norm(w) <= 1e-6 * np.linalg.norm(way):
            w = np.cross(u, np.eye(3)[np.abs(u).argmin()])
        w /= np.linalg.norm(w)
        half, u = 2 * np.outer(w, w) - np.eye(3), -u
    x, y, z = np.cross(u, v)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.eye(3) + k + k @ k / (1 + float(u @ v))) @ half
