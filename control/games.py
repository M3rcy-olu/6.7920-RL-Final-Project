"""Games, exact Q*, feedback points and conditions for Experiment 2 (D14).

Every game is an exact tabular ``Model`` (see ``prediction.model``). On top of
it this module builds:

* ``q_star``: optimal action values of the unmodified world (gamma = 0.99;
  end-only reward in the chain worlds). The feedback oracle's good action at a
  state is its argmax.
* feedback points: a point is a set of states. In the chain worlds the
  critical point of room k is every state facing room k's correct key with
  nothing carried, and the non-critical point is every state right after that
  pickup. In FrozenLake and CliffWalking a point is one cell.
* the route: states on the optimal route (chain worlds) or the cells the
  frozen policy visits (toy-text), used as the pool for random placement.
* conditions: which points get feedback. Random placement draws its points
  per seed (``draw_condition``).

Decisions behind every number here are recorded in D14 of the decision doc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import gymnasium as gym
import numpy as np

import mini_envs  # noqa: F401  (registers ids)
from mini_envs.chain_rooms import transition_table
from prediction.model import Model, load_policy, occupancy, policy_matrix, toy_text_model

GAMMA = 0.99
# Chain worlds start Q at 1 - beta = 0.5, the most any single reward pays with feedback
# (decided 2026-11-29, D14). Q0 = 1 made every feedback condition explore far longer and
# collapse; Q0 = 0 never learns (end-only reward). Chosen on none and random only.
CHAIN_Q0 = 0.5
BETA = 0.5
EPSILON = 0.1
PICKUP = 3  # chain-world action index (left, right, forward, pickup, toggle)

CHAIN_GAMES = ("MiniGrid-Proj-Chain-Cost-Graded-v0", "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0")
TOY_GAMES = ("FrozenLake-v1", "CliffWalking-v1")
GAMES = CHAIN_GAMES + TOY_GAMES
SHORT = {
    "MiniGrid-Proj-Chain-Cost-Graded-v0": "cost_graded",
    "MiniGrid-Proj-Chain-Cost-Graded-Rev-v0": "cost_graded_rev",
    "FrozenLake-v1": "frozen_lake",
    "CliffWalking-v1": "cliff_walking",
}

# FrozenLake bands (two cells each, visit-matched) and CliffWalking points.
FROZEN_BANDS = {"high": (13, 10), "mid": (1, 3), "low": (14, 2)}
FROZEN_START, FROZEN_GOAL = 0, 15
# Part B (D14): cells reached equally often by the exploring learner (51% of episodes each),
# ranked by its own criticality: 13 (0.0089) against 14 (0.0046). 10 ties 13 and joins the pool.
FROZEN_PATH_CRITICAL, FROZEN_PATH_NONCRITICAL, FROZEN_PATH_POOL = 13, 14, (10, 13, 14)
CLIFF_CRITICAL, CLIFF_NONCRITICAL = (25, 34), (24, 35)
CLIFF_START, CLIFF_GOAL, CLIFF_OPTIMAL_RETURN = 36, 47, 13.0
CLIFF_PENALTY = -100.0


@dataclass
class Game:
    env_id: str
    model: Model
    q_star: np.ndarray            # (S, A) optimal values of the unmodified world
    q0: float                     # initial Q: largest return (chain worlds: 0.5, see CHAIN_Q0)
    scale: float                  # feedback size unit (1, or 13 in CliffWalking)
    cost_game: bool               # True: rewards are costs, goal step charged beta*scale
    critical: dict                # name -> tuple of points (each a frozenset of state ids)
    noncritical: dict             # name -> tuple of points
    route: np.ndarray             # optimal-route states, in order (start first)
    pool: np.ndarray              # states random placement may draw from
    candidates: tuple = ()        # all candidate points, for visit (detour) counts
    optimal_steps: int = 0        # L*: steps on the optimal route
    labels: dict = field(default_factory=dict)  # point -> readable label
    # Part B (CliffWalking): criticality along the route the exploring learner takes (D14)
    path_q: np.ndarray | None = None      # (S, A) optimal values for an agent that keeps epsilon
    path_route: np.ndarray | None = None  # greedy route under path_q, in order (start first)
    path_pool: np.ndarray | None = None   # path_random draws from here

    @property
    def n_states(self) -> int:
        return self.model.n_states

    @property
    def n_actions(self) -> int:
        return self.model.n_actions


def q_value_iteration(model: Model, gamma: float = GAMMA, tol: float = 1e-12, max_iter: int = 200_000) -> np.ndarray:
    """Exact Q* of a (possibly stochastic) model."""
    v = np.zeros(model.n_states)
    for _ in range(max_iter):
        cont = np.where(model.done, 0.0, v[model.next])
        q = (model.prob * (model.reward + gamma * cont)).sum(axis=2)
        v_new = q.max(axis=1)
        if np.abs(v_new - v).max() < tol:
            return q
        v = v_new
    raise RuntimeError("value iteration did not converge")


def eps_soft_q(model: Model, epsilon: float = EPSILON, gamma: float = GAMMA, tol: float = 1e-12,
               max_iter: int = 200_000) -> np.ndarray:
    """Exact optimal Q for an agent that explores with epsilon forever (what Sarsa(lambda) with
    fixed epsilon converges to): backups use (1 - eps) max + eps mean over next actions."""
    v = np.zeros(model.n_states)
    for _ in range(max_iter):
        q = (model.prob * (model.reward + gamma * np.where(model.done, 0.0, v[model.next]))).sum(axis=2)
        v_new = (1 - epsilon) * q.max(axis=1) + epsilon * q.mean(axis=1)
        if np.abs(v_new - v).max() < tol:
            return q
        v = v_new
    raise RuntimeError("value iteration did not converge")


def best_actions(q_row: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    return np.flatnonzero(q_row >= q_row.max() - tol)


# ---- chain worlds ------------------------------------------------------------------------
def _chain_game(env_id: str) -> Game:
    env = gym.make(env_id, feedback_every=None).unwrapped
    t = transition_table(env)
    S, A = t.next.shape
    start = np.zeros(S)
    start[t.start] = 1.0
    model = Model(env_id, np.ones((S, A, 1)), t.next[..., None].astype(np.int64),
                  t.reward[..., None].astype(float), t.terminal[..., None].astype(bool), start,
                  [s for s in t.states])
    q = q_value_iteration(model)

    critical, noncritical, labels = {}, {}, {}
    rooms = []
    # States where success is no longer possible (V* = 0 after a cost-1 wrong
    # door) are left out of the points, as in D14: every action ties there, so
    # the oracle has nothing to say.
    live = q.max(axis=1) > 1e-12
    for k in range(env.n_rooms):
        color = env.door_colors[k][env.correct_door[k]]
        crit = frozenset(i for i, s in enumerate(t.states)
                         if live[i] and s[4] == k and s[3] is None and s[5] is None
                         and t.states[t.next[i, PICKUP]][3] == color)
        after = frozenset(int(t.next[i, PICKUP]) for i in crit)
        if not crit or not after:
            raise RuntimeError(f"room {k}: no feedback point found")
        rooms.append((crit, after))
        critical[f"critical_room{k}"] = (crit,)
        noncritical[f"noncritical_room{k}"] = (after,)
        labels[crit], labels[after] = f"pickup room {k}", f"after pickup room {k}"
    critical["critical"] = tuple(c for c, _ in rooms)
    noncritical["noncritical"] = tuple(a for _, a in rooms)

    # Optimal route: greedy Q* rollout (deterministic; ties to the lowest index).
    route, s = [t.start], t.start
    for _ in range(10 * S):
        a = int(np.argmax(q[s]))
        if t.terminal[s, a]:
            break
        s = int(t.next[s, a])
        route.append(s)
    route = np.array(route)
    pool = route[1:]  # random placement: route states after the start (visited once each)
    cands = tuple(c for pair in rooms for c in pair)
    return Game(env_id, model, q, q0=CHAIN_Q0, scale=1.0, cost_game=False, critical=critical,
                noncritical=noncritical, route=route, pool=pool, candidates=cands,
                optimal_steps=len(route), labels=labels)


# ---- toy-text games ----------------------------------------------------------------------
def _cells(*cells) -> tuple:
    return tuple(frozenset([c]) for c in cells)


def _toy_game(env_id: str) -> Game:
    model = toy_text_model(env_id)
    q = q_value_iteration(model)
    if env_id == "FrozenLake-v1":
        critical = {"high": _cells(*FROZEN_BANDS["high"]), "mid": _cells(*FROZEN_BANDS["mid"]),
                    "path_critical": _cells(FROZEN_PATH_CRITICAL)}
        noncritical = {"low": _cells(*FROZEN_BANDS["low"]), "path_noncritical": _cells(FROZEN_PATH_NONCRITICAL)}
        policy = load_policy("q_learning/policies/frozen_lake.json")
        visits = occupancy(model, policy_matrix(model, policy, EPSILON), policy.max_steps)
        band = [c for cells in FROZEN_BANDS.values() for c in cells]
        lo, hi = visits[band].min() / 2, visits[band].max() * 1.5
        live = [s for s in range(model.n_states) if s not in (FROZEN_START, FROZEN_GOAL)
                and not model.done[s].all() and visits[s] > 0]
        pool = np.array([s for s in live if lo <= visits[s] <= hi])
        route = np.array([FROZEN_START] + live)  # FrozenLake has no single route
        cands = _cells(*sorted(set(band) | set(pool.tolist())))
        return Game(env_id, model, q, q0=1.0, scale=1.0, cost_game=False, critical=critical,
                    noncritical=noncritical, route=route, pool=pool, candidates=cands,
                    optimal_steps=6, labels={c: f"cell {min(c)}" for c in cands},
                    path_q=eps_soft_q(model), path_route=route, path_pool=np.array(FROZEN_PATH_POOL))
    if env_id == "CliffWalking-v1":
        route, s = [CLIFF_START], CLIFF_START
        while s != CLIFF_GOAL:
            a = int(np.argmax(q[s]))
            s = int(model.next[s, a, 0])
            route.append(s)
        route = np.array(route[:-1])  # 36, 24..35 (13 states)
        critical = {"critical": _cells(*CLIFF_CRITICAL)}
        noncritical = {"noncritical": _cells(*CLIFF_NONCRITICAL)}
        pool = route[route != CLIFF_START]
        cands = _cells(*pool.tolist())
        # Part B: the exploring learner's own route (the safe row) and its criticality.
        qe = eps_soft_q(model)
        path, s = [CLIFF_START], CLIFF_START
        while s != CLIFF_GOAL:
            s = int(model.next[s, int(np.argmax(qe[s])), 0])
            path.append(s)
        path = np.array(path[:-1])  # 36, 24, 12..23, 35
        path_pool = path[path != CLIFF_START]
        si = qe[path_pool].var(axis=1)
        order = path_pool[np.argsort(-si, kind="stable")]
        critical["path_critical"] = _cells(*sorted(order[:2].tolist()))
        noncritical["path_noncritical"] = _cells(*sorted(order[-2:].tolist()))
        return Game(env_id, model, q, q0=0.0, scale=CLIFF_OPTIMAL_RETURN, cost_game=True,
                    critical=critical, noncritical=noncritical, route=route, pool=pool,
                    candidates=cands, optimal_steps=len(route), labels={c: f"cell {min(c)}" for c in cands},
                    path_q=qe, path_route=path, path_pool=path_pool)
    raise ValueError(env_id)


@lru_cache(maxsize=None)
def get_game(env_id: str) -> Game:
    return _chain_game(env_id) if env_id in CHAIN_GAMES else _toy_game(env_id)


# ---- conditions --------------------------------------------------------------------------
def condition_names(env_id: str) -> list[str]:
    """Every condition of a game, in report order."""
    g = get_game(env_id)
    if env_id in CHAIN_GAMES:
        n_rooms = len(g.critical) - 1
        names = ["none", "random4", "critical", "noncritical", "random1"]
        for k in range(n_rooms):
            names += [f"critical_room{k}", f"noncritical_room{k}"]
        return names
    a = [c for c in g.critical if not c.startswith("path_")] + [c for c in g.noncritical if not c.startswith("path_")]
    b = ([f"path_random{len(g.critical['path_critical'])}", "path_critical", "path_noncritical"]
         if g.path_q is not None else [])
    return ["none", "random2", *a, *b]


def draw_condition(env_id: str, name: str, rng: np.random.Generator) -> tuple:
    """The condition's feedback points (a tuple of frozensets of states)."""
    g = get_game(env_id)
    if name == "none":
        return ()
    if name.startswith("path_random"):
        n = int(name[len("path_random"):])
        picks = rng.choice(len(g.path_pool), size=n, replace=False)
        return tuple(frozenset([int(g.path_pool[i])]) for i in sorted(picks))
    if name.startswith("random"):
        n = int(name[len("random"):])
        picks = rng.choice(len(g.pool), size=n, replace=False)
        return tuple(frozenset([int(g.pool[i])]) for i in sorted(picks))
    if name in g.critical:
        return g.critical[name]
    if name in g.noncritical:
        return g.noncritical[name]
    raise ValueError(f"{env_id}: unknown condition {name}")


@dataclass
class Feedback:
    """Everything a run needs to pay feedback."""

    points: tuple                 # tuple of frozensets of states
    point_of: np.ndarray          # (S,) point index or -1
    good: np.ndarray              # (S,) oracle action at point states, -1 elsewhere
    size: float                   # +size for the good action, -size otherwise
    goal_factor: float            # positive rewards are multiplied by this
    goal_charge: float            # added to the final (done) reward in cost games

    @property
    def n(self) -> int:
        return len(self.points)


def make_feedback(env_id: str, points: tuple, rng: np.random.Generator, beta: float = BETA,
                  oracle_q: np.ndarray | None = None) -> Feedback:
    """Oracle actions (ties broken uniformly, once per seed) and payout sizes.

    oracle_q: values whose best actions are "good" (default Q*; Part B uses path_q)."""
    g = get_game(env_id)
    oq = g.q_star if oracle_q is None else oracle_q
    point_of = np.full(g.n_states, -1, dtype=np.int64)
    good = np.full(g.n_states, -1, dtype=np.int64)
    for p, states in enumerate(points):
        for s in sorted(states):
            if point_of[s] >= 0:
                raise ValueError(f"state {s} is in two feedback points")
            point_of[s] = p
            good[s] = int(rng.choice(best_actions(oq[s])))
    n = len(points)
    if n == 0:
        return Feedback(points, point_of, good, 0.0, 1.0, 0.0)
    size = beta / n * g.scale
    if g.cost_game:
        return Feedback(points, point_of, good, size, 1.0, -beta * g.scale)
    return Feedback(points, point_of, good, size, 1.0 - beta, 0.0)


def adjust_reward(fb: Feedback, r: float, done: bool) -> float:
    """The environment reward after moving beta of it to the feedback points."""
    if fb.n == 0:
        return r
    if r > 0:
        r *= fb.goal_factor
    if done:
        r += fb.goal_charge
    return r


def optimal_success(env_id: str, horizon: int) -> float:
    """Best possible probability of success within `horizon` steps (backward induction).

    Success: reaching the goal (FrozenLake), reaching it without falling
    (CliffWalking), a full-return episode (chain worlds; deterministic, so 1).
    """
    g = get_game(env_id)
    if env_id != "FrozenLake-v1":
        return 1.0
    m = g.model
    win = (m.reward > 0).astype(float)
    v = np.zeros(m.n_states)
    for _ in range(horizon):
        v = (m.prob * (win + np.where(m.done, 0.0, v[m.next]))).sum(axis=2).max(axis=1)
    return float(v[int(np.argmax(m.start))])
