"""Blocksworld: states, moves, random problems, and a shortest-plan solver.

A state is a set of towers plus the block in the hand (if any).
A move is a tuple, one of:
    ("pick-up", x)        take x from the table
    ("put-down", x)       put the held block x on the table
    ("unstack", x, y)     take x off y
    ("stack", x, y)       put the held block x on y
A plan is a list of moves.
"""

import heapq
import math
import itertools
from dataclasses import dataclass

COLORS = ["red", "blue", "orange", "yellow", "white", "black", "green", "purple", "pink", "brown", "gray", "cyan"]


@dataclass(frozen=True)
class State:
    towers: frozenset      # each tower is a tuple of blocks, bottom -> top
    holding: str = None    # the block in the hand, or None

    def stack_pairs(self):
        """All (above, below) pairs: `above` sits directly on `below`."""
        _pairs = set()
        for tower in self.towers:
            for below, above in zip(tower, tower[1:]):
                _pairs.add((above, below))
        return _pairs

    @classmethod
    def random_state(cls, blocks, rng, slots=None):
        """
        A uniformly random state with at most `slots` towers; hand empty.

        With n blocks there are L(n, t) = C(n-1, t-1) * n! / t! states with t towers (Lah
        numbers). Draw t with weight L(n, t), then shuffle the blocks and cut them at t-1
        distinct random places: every state with t towers comes from exactly t! (order, cuts)
        pairs (one per order of its towers), so each is equally likely.
        Args:
            blocks: ["red", "yellow", "blue", "white", "pink"]
            rng: (random generator)
            slots: (int | None)
        """
        n = len(blocks)
        max_towers = n if slots is None else min(n, slots)
        counts = range(1, max_towers + 1)
        weights = [math.comb(n - 1, t - 1) * math.factorial(n) // math.factorial(t) for t in counts]
        num_towers = rng.choices(counts, weights)[0]

        order = list(blocks)
        rng.shuffle(order)
        cuts = sorted(rng.sample(range(1, n), num_towers - 1))
        towers = [tuple(order[i:j]) for i, j in zip([0] + cuts, cuts + [n])]
        return cls(frozenset(towers))

    def all_legal_moves(self, slots=None):
        """Every legal (move, next state) pair, in a fixed order so the search is reproducible."""
        result = []
        towers = sorted(self.towers, key=lambda tower: tower[-1])
        held = self.holding

        if held is None:                               # take the top block of any tower
            for tower in towers:
                top, rest = tower[-1], tower[:-1]
                if rest:
                    move, new_towers = ("unstack", top, rest[-1]), self.towers - {tower} | {rest}
                else:
                    move, new_towers = ("pick-up", top), self.towers - {tower}
                result.append((move, State(new_towers, holding=top)))
            return result

        if slots is None or len(towers) < slots:       # put the held block down as a new tower
            result.append((("put-down", held), State(self.towers | {(held,)})))
        for tower in towers:                           # or stack it on any tower
            new_towers = self.towers - {tower} | {tower + (held,)}
            result.append((("stack", held, tower[-1]), State(new_towers)))
        return result


@dataclass(frozen=True)
class Problem:
    blocks: tuple          # colours, in the order used when describing a state
    init: State
    goal: frozenset        # (above, below) pairs that must hold
    slots: int = None      # max number of towers on the table; None = unlimited

    @classmethod
    def random_problem(cls, num_blocks, rng, slots=None):
        """Random initial state; the goal is every (above, below) pair of a second random state,
        as in PlanBench (blocks on the table in that state are left out of the goal)."""
        while True:
            blocks = tuple(sorted(rng.sample(COLORS, num_blocks), key=COLORS.index))  # PlanBench lists blocks in colour order
            init = State.random_state(blocks, rng, slots)
            goal = State.random_state(blocks, rng, slots).stack_pairs()
            if not goal:                               # every block on the table: nothing to ask for
                continue
            return cls(blocks, init, frozenset(goal), slots)

    def _heuristic(self, state):
        """Each unmet goal pair (x on y) needs a stack of x, plus a pick-up/unstack unless x is held."""
        unmet = self.goal - state.stack_pairs()
        return sum(1 if above == state.holding else 2 for above, _ in unmet)

    def solve(self):
        """Shortest plan by A*; [] if the goal already holds, None if it cannot be reached."""
        goal, start = self.goal, self.init
        cost = {start: 0}                              # fewest moves found so far to reach a state
        came_from = {}                                 # state -> (previous state, move)
        order = itertools.count()                      # tie-breaker: states never get compared
        frontier = [(self._heuristic(start), 0, next(order), start)]

        while frontier:
            _, moves_so_far, _, state = heapq.heappop(frontier)
            if moves_so_far > cost[state]:
                continue                               # a shorter way to this state was found later
            if goal <= state.stack_pairs():
                plan = []
                while state in came_from:
                    state, move = came_from[state]
                    plan.append(move)
                return plan[::-1]
            for move, next_state in state.all_legal_moves(self.slots):
                new_cost = moves_so_far + 1
                if new_cost < cost.get(next_state, float("inf")):
                    cost[next_state] = new_cost
                    came_from[next_state] = (state, move)
                    estimate = new_cost + self._heuristic(next_state)
                    heapq.heappush(frontier, (estimate, new_cost, next(order), next_state))
        return None
