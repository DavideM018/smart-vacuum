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


def test_a_star_matches_uniform_cost_search():
    for problem in PROBLEMS:
        assert risolvi(problem, "A*")["costo"] == risolvi(problem, "UCS")["costo"]


def test_heuristic_is_consistent_on_every_reachable_state():
    # Consistent, and zero at the goal: therefore also admissible.
    for problem in PROBLEMS[:10]:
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
