"""An integer restricted incumbent search in the full water-level direction."""

from collections import deque
from math import isfinite
from operator import index
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array

from model import energy, route_profile, witness


def _physical_path(g, raw):
    """Check the actual visit order, including zero-role or other connector stops."""
    try:
        path = tuple(index(i) for i in raw)
    except TypeError:
        return ()
    n = len(g["supply"])
    if not path or len(path) != len(set(path)) or any(i <= 0 or i >= n for i in path):
        return ()
    travel, service = g["travel"], g["service"]
    previous, duration = 0, 0
    for node in path:
        duration += travel[previous][node] + service[node]
        if duration > g["limit"]:
            return ()
        previous = node
    return path if duration + travel[previous][0] <= g["limit"] else ()


def _atoms(g, path):
    return tuple(sorted((q, h) for q, h, _ in route_profile(g, path) if q and h))


def _projection(direction, route):
    return sum(min(q * j, r * h) for q, h in direction for r, j in route)


def _greedy(order, masks, k, seed=None):
    used, selected = (0, []) if seed is None else (masks[seed], [seed])
    for column in order:
        if used & masks[column]:
            continue
        selected.append(column)
        used |= masks[column]
        if len(selected) == k:
            break
    return selected


def diverse_seeds(g, primal, limit=320):
    """Keep the incumbent's best columns and diversify the rest by first supplier."""
    limit = index(limit)
    if limit <= 0:
        return []
    candidates = primal.seeds(4200 + g["vehicles"])
    head = g["supply"]
    elite = min(limit, max(g["vehicles"], min(24, limit // 4)))
    chosen = [list(path) for path in candidates[:elite]]
    seen = {frozenset(path) for path in chosen}
    by_supplier = {}
    for path in candidates[elite:]:
        occupied = frozenset(path)
        if occupied in seen:
            continue
        seen.add(occupied)
        first = next((node for node in path if head[node]), 0)
        by_supplier.setdefault(first, []).append(path)
    groups = deque(iter(paths) for paths in by_supplier.values())
    while groups and len(chosen) < limit:
        group = groups.popleft()
        path = next(group, None)
        if path is not None:
            chosen.append(list(path))
            groups.append(group)
    return chosen


def complement_paths(g, paths, incumbent, seconds):
    """Propose original columns by reserving one route and rebuilding its complement."""
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("complement search duration must be finite and nonnegative")
    if g["vehicles"] < 2 or not seconds:
        return []
    from primal import Primal

    start = monotonic()
    deadline = start + seconds
    incumbent = [tuple(path) for path in incumbent if path]
    witness(g, [list(path) for path in incumbent])
    fixed_profiles = [_atoms(g, path) for path in incumbent]
    full_direction = tuple(atom for profile in fixed_profiles for atom in profile)
    fixed_masks = [sum(1 << node for node in path) for path in incumbent]
    existing = {frozenset(path) for path in incumbent}
    pool = []
    for raw in paths:
        if monotonic() >= start + .25 * seconds:
            break
        path = _physical_path(g, raw)
        used = frozenset(path)
        if not used or used in existing:
            continue
        existing.add(used)
        atoms = _atoms(g, path)
        if not atoms:
            continue
        mask = sum(1 << node for node in path)
        keep = [i for i, fixed in enumerate(fixed_masks) if not mask & fixed]
        compatible = tuple(atom for i in keep for atom in fixed_profiles[i])
        # Prefer strong reservations that already fit complementary incumbent lanes.
        basis = energy((*atoms, *compatible))
        rank = 2 * basis + _projection(full_direction, atoms)
        pool.append((rank, path, used, keep))
    pool.sort(key=lambda item: -item[0])
    chosen = []
    for _rank, path, used, keep in pool:
        if any(len(used & other) * 4 > len(used | other) * 3 for _, other, _ in chosen):
            continue
        chosen.append((path, used, keep))
        if len(chosen) == 3:
            break

    generated = []
    n = len(g["supply"])
    for j, (path, used, keep) in enumerate(chosen):
        remaining = deadline - monotonic()
        if remaining <= .01:
            break
        nodes = [node for node in range(n) if node not in used]
        local = {node: v for v, node in enumerate(nodes)}
        residual = {
            **{name: [g[name][v] for v in nodes] for name in ("supply", "population", "service")},
            "travel": [[g["travel"][u][v] for v in nodes] for u in nodes],
            "capacity": g["capacity"],
            "limit": g["limit"],
            "vehicles": g["vehicles"] - 1,
        }
        rebuilt = Primal(residual)
        offered = [[local[node] for node in incumbent[i]] for i in keep]
        for i, previous in enumerate(incumbent):
            if i in keep or len(offered) >= residual["vehicles"]:
                continue
            trimmed = _physical_path(g, (node for node in previous if node not in used))
            if trimmed and _atoms(g, trimmed):
                offered.append([local[node] for node in trimmed])
        rebuilt.offer_fleet(offered[: residual["vehicles"]])
        routes = rebuilt.advance(max(0, min(deadline - monotonic(), remaining / (len(chosen) - j))))
        full = [list(path), *([nodes[node] for node in route] for route in routes)]
        witness(g, full)
        generated.extend(full)
    return generated


def choose_fleet(g, paths, incumbent, seconds):
    """Return a verified incumbent from a time-bounded finite route pool.

    HiGHS selects columns in a fixed projection direction. Original directed
    arcs, mutual station exclusion and full nonlinear energy determine whether
    the returned route set can replace the incumbent.
    """
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("restricted incumbent duration must be finite and nonnegative")
    start = monotonic()
    deadline = start + seconds
    k = g["vehicles"]
    best = [list(map(index, path)) for path in incumbent if path]
    best_energy, _ = witness(g, best)
    if not k or monotonic() >= deadline:
        return best

    source = tuple(tuple(path) for path in best)
    candidates, profiles, masks = [], [], []
    exact_paths, signatures = set(), set()

    def add(path):
        if path in exact_paths:
            return
        exact_paths.add(path)
        profile = _atoms(g, path)
        if not profile:
            return
        mask = sum(1 << i for i in path)
        signature = (mask, profile)
        if signature in signatures:
            return
        signatures.add(signature)
        candidates.append(path)
        profiles.append(profile)
        masks.append(mask)

    for path in source:
        add(path)
    for raw in paths:
        if monotonic() >= start + seconds * .60:
            break
        path = _physical_path(g, raw)
        if path:
            add(path)
    if not candidates:
        return best
    positions = {path: j for j, path in enumerate(candidates)}
    active = [positions[p] for p in source if p in positions]

    def feasible(choices):
        if not choices or len(choices) > k:
            return False
        used = 0
        for col in choices:
            if used & masks[col]:
                return False
            used |= masks[col]
        return True

    def accept(choices):
        nonlocal best, best_energy, active
        if not feasible(choices):
            return False
        result = [list(candidates[col]) for col in choices]
        forecast = energy(atom for col in choices for atom in profiles[col])
        if forecast <= best_energy:
            return False
        actual, _ = witness(g, result)
        if actual != forecast:
            raise ArithmeticError("restricted incumbent water-level replay disagrees")
        best, best_energy, active = result, actual, list(choices)
        return True

    count = len(candidates)
    standalone = [_projection(profile, profile) for profile in profiles]
    strength = sorted(range(count), key=lambda j: (-standalone[j], j))
    if k == 1:
        accept(strength[:1])
        return best
    accept(_greedy(strength, masks, k))
    # Reassess one-slot exchanges by their actual quadratic increment. A
    # route can improve the norm without increasing the incumbent's projection.
    for omitted in [*active, None][:k]:
        if monotonic() >= deadline:
            return best
        if omitted not in active and len(active) >= k:
            continue
        fixed = [j for j in active if j != omitted]
        fixed_mask = sum(masks[j] for j in fixed)
        fixed_profile = tuple(atom for j in fixed for atom in profiles[j])
        chosen = max((j for j in range(count) if not (masks[j] & fixed_mask)),
                     key=lambda j: standalone[j] + 2 * _projection(fixed_profile, profiles[j]),
                     default=None)
        if chosen is not None:
            accept([*fixed, chosen])
    if monotonic() >= deadline:
        return best

    n = len(g["supply"])
    indices, indptr = [], [0]
    for path in candidates:
        indices.extend(sorted(path))
        indices.append(n)
        indptr.append(len(indices))
    matrix = csc_array(
        (np.ones(len(indices)), np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int32)), shape=(n + 1, count),
    )
    matching = LinearConstraint(matrix, 0, np.r_[np.ones(n), k])
    bounds = Bounds(0, 1)
    integer = np.ones(count, dtype=np.uint8)

    stock, people = sum(g["supply"]), sum(g["population"])
    restarts = [((stock, h),) for h in (people, 2 * people, max(1, people // 2))]
    supplier = g["supply"]
    heads = {}
    for j in strength:
        first = next((i for i in candidates[j] if supplier[i]), 0)
        heads.setdefault(first, j)
    distinct_seeds = list(heads.values())[:12]
    seen_directions = set()
    restart = 0
    partial = []
    overrun = 0.0

    def direction():
        return tuple(sorted(atom for col in active for atom in profiles[col]))

    head = direction()
    while monotonic() < deadline:
        if not head or head in seen_directions:
            if restart < len(restarts):
                head = restarts[restart]
            elif restart - len(restarts) < len(distinct_seeds):
                seed = distinct_seeds[restart - len(restarts)]
                routes = _greedy(strength, masks, k, seed)
                accept(routes)
                head = tuple(sorted(atom for j in routes for atom in profiles[j]))
            else:
                break
            restart += 1
            continue
        seen_directions.add(head)
        scores = [_projection(head, profile) for profile in profiles]
        order = sorted(range(count), key=lambda j: (-scores[j], -standalone[j], j))
        changed = accept(_greedy((j for j in order if scores[j] > 0), masks, k))
        remaining = deadline - monotonic()
        reserve = max(0.015, overrun)
        if remaining <= reserve:
            break
        cap = min(remaining - reserve, max(0.04, seconds * .23))
        peak = max(scores)
        if peak:
            objective = np.fromiter(
                (-(score * 1_000_000) / peak for score in scores),
                dtype=np.float64, count=count,
            )
            started = monotonic()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Unrecognized options detected:.*",
                                        category=RuntimeWarning)
                result = milp(
                    objective, integrality=integer, bounds=bounds, constraints=matching,
                    options={"time_limit": cap, "threads": 1, "parallel": False},
                )
            overrun = max(overrun, monotonic() - started - cap)
            if result.x is not None:
                chosen = [j for j, value in enumerate(result.x) if value > .5]
                if feasible(chosen):
                    changed = accept(chosen) or changed
                    partial = chosen
        # A different feasible mode can define a useful direction even when its
        # own norm was below the best. Keep the incumbent monotone throughout.
        if changed:
            head = direction()
        else:
            head = tuple(sorted(atom for j in partial for atom in profiles[j]))
    return best
