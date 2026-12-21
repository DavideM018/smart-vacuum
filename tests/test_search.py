"""Search tests: plans are valid, A* is optimal, the heuristic is admissible and consistent."""
import random

import pytest

from smart_vacuum.aima_search import Node
from smart_vacuum.algorithm import ALGORITMI, risolvi
from smart_vacuum.problem import crea_problema
from scripts.benchmark import griglia_casuale


def random_problems(n, how_many, seed=0):
    rng = random.Random(seed)
    problems = []
    while len(problems) < how_many:
        problem, _ = crea_problema(griglia_casuale(n, rng, [4, 3, 2, 1.5]), n)
        if not problem.stanze_irraggiungibili():
            problems.append(problem)
    return problems


PROBLEMS = random_problems(3, 25) + random_problems(4, 5)


def reachable_states(problem):
    seen, frontier = {problem.initial}, [problem.initial]
    while frontier:
        state = frontier.pop()
        for action in problem.actions(state):
            child = problem.result(state, action)
            if child not in seen:
                seen.add(child)
                frontier.append(child)
    return seen


@pytest.mark.parametrize("name", list(ALGORITMI))
def test_plans_reach_the_goal_with_the_declared_cost(name):
    for problem in PROBLEMS:
        result = risolvi(problem, name)
        assert result["esito"] == "risolto"
        state, cost = problem.initial, 0
        for action in result["azioni"]:
            assert action in problem.actions(state)
            child = problem.result(state, action)
            cost = problem.path_cost(cost, state, action, child)
            state = child
        assert problem.goal_test(state)
        assert cost == result["costo"]


def optimal_cost(problem):
    """Independent answer: Held-Karp dynamic programming over the order of the dirty rooms."""
    grid, start = problem.initial
    dirty = [i for i, cell in enumerate(grid) if cell in "DV"]
    cleaning = sum(3 if cell == "D" else 6 for cell in grid if cell in "DV")
    dist, finish = problem.distanze, problem.robot_finale
    if not dirty:
        return dist[start][finish]
    best = {(frozenset([d]), d): dist[start][d] for d in dirty}
    for _ in dirty[1:]:
        longer = {}
        for (visited, last), cost in best.items():
            for d in dirty:
                if d not in visited:
                    key = (visited | {d}, d)
                    longer[key] = min(longer.get(key, float("inf")), cost + dist[last][d])
        best = longer
    return cleaning + min(cost + dist[last][finish] for (_, last), cost in best.items())


@pytest.mark.parametrize("name", ["BFS", "UCS", "A*"])
def test_plans_are_optimal(name):
    for problem in PROBLEMS:
        assert risolvi(problem, name)["costo"] == optimal_cost(problem)


def test_a_star_solves_the_5x5_example_quickly():
    problem, _ = crea_problema(list("XDCVXVCSFVDVCXXCXDVCDVXCV"), 5)
    result = risolvi(problem, "A*", limite_nodi=5000)
    assert result["costo"] == optimal_cost(problem) == 79


def test_cleaning_immediately_does_not_change_the_optimal_cost():
    for problem in PROBLEMS:
        n = problem.grid_size
        free, _ = crea_problema(list(problem.initial[0]), n, pulizia_immediata=False)
        assert risolvi(free, "UCS")["costo"] == risolvi(problem, "A*")["costo"]


def test_heuristic_is_consistent_on_every_reachable_state():
    # Consistent, and zero at the goal: therefore also admissible.
    # Checked without the "clean immediately" rule too, which reaches many more states.
    small = [p for p in PROBLEMS if p.grid_size == 3][:10]
    small += [crea_problema(list(p.initial[0]), 3, pulizia_immediata=False)[0] for p in small]
    for problem in small:
        for state in reachable_states(problem):
            h = problem.h(Node(state))
            if problem.goal_test(state):
                assert h == 0
            for action in problem.actions(state):
                child = problem.result(state, action)
                step_cost = problem.path_cost(0, state, action, child)
                assert h <= step_cost + problem.h(Node(child))


def test_isolated_rooms_are_reported():
    blocked, _ = crea_problema(list("SXDCXXFCC"), 3)
    assert blocked.stanze_irraggiungibili() == [(2, "D")]
    assert risolvi(blocked, "A*")["esito"] == "senza soluzione"


def test_grid_needs_exactly_one_start():
    with pytest.raises(ValueError):
        crea_problema(list("SSFCCCCCC"), 3)
