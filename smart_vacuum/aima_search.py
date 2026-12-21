"""
Classi e algoritmi di ricerca di AIMA-python (capitolo 3).

Fonte: https://github.com/aimacode/aima-python (file aima/search.py), licenza MIT,
vedi licenses/AIMA.txt. Qui c'è solo la parte usata dal progetto, perché il
pacchetto `aima3` su PyPI non è più mantenuto e non si installa con Python recenti.

Problem, Node e InstrumentedProblem sono quelli di AIMA. Gli algoritmi seguono le
figure del libro (3.11, 3.14 e A*). L'unica differenza è nella frontiera: AIMA cerca
un nodo nella frontiera scorrendola tutta (tempo lineare), qui si usa un dizionario
stato -> miglior costo, così la ricerca resta veloce anche su griglie più grandi.
Il comportamento (ordine di espansione e soluzione restituita) è lo stesso.
"""

import heapq
import itertools
from collections import deque


class Problem:
    """Classe astratta per un problema formale. Le sottoclassi ridefiniscono
    actions e result, e se serve __init__, goal_test, path_cost e h."""

    def __init__(self, initial, goal=None):
        self.initial = initial
        self.goal = goal

    def actions(self, state):
        raise NotImplementedError

    def result(self, state, action):
        raise NotImplementedError

    def goal_test(self, state):
        if isinstance(self.goal, list):
            return state in self.goal
        return state == self.goal

    def path_cost(self, c, state1, action, state2):
        return c + 1

    def h(self, node):
        """Euristica: di default 0 (nessuna informazione)."""
        return 0


class Node:
    """Nodo dell'albero di ricerca: stato, padre, azione che lo ha generato e
    costo del cammino g(n) dalla radice."""

    def __init__(self, state, parent=None, action=None, path_cost=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost
        self.depth = parent.depth + 1 if parent else 0

    def __repr__(self):
        return "<Node {}>".format(self.state)

    def __lt__(self, node):
        return self.state < node.state

    def expand(self, problem):
        """Nodi raggiungibili con un'azione da questo nodo."""
        return [self.child_node(problem, action) for action in problem.actions(self.state)]

    def child_node(self, problem, action):
        """[Figura 3.10]"""
        next_state = problem.result(self.state, action)
        return Node(next_state, self, action,
                    problem.path_cost(self.path_cost, self.state, action, next_state))

    def solution(self):
        """Sequenza di azioni dalla radice a questo nodo."""
        return [node.action for node in self.path()[1:]]

    def path(self):
        """Lista dei nodi dalla radice a questo nodo."""
        node, path_back = self, []
        while node:
            path_back.append(node)
            node = node.parent
        return list(reversed(path_back))

    def __eq__(self, other):
        return isinstance(other, Node) and self.state == other.state

    def __hash__(self):
        return hash(self.state)


class InstrumentedProblem(Problem):
    """Delega a un problema e tiene le statistiche: quante volte sono state chieste
    le azioni (nodi espansi), quanti goal test e quanti stati generati."""

    def __init__(self, problem):
        self.problem = problem
        self.succs = self.goal_tests = self.states = 0
        self.found = None

    def actions(self, state):
        self.succs += 1
        return self.problem.actions(state)

    def result(self, state, action):
        self.states += 1
        return self.problem.result(state, action)

    def goal_test(self, state):
        self.goal_tests += 1
        result = self.problem.goal_test(state)
        if result:
            self.found = state
        return result

    def path_cost(self, c, state1, action, state2):
        return self.problem.path_cost(c, state1, action, state2)

    def h(self, node):
        return self.problem.h(node)

    def __getattr__(self, attr):
        return getattr(self.problem, attr)


#################### RICERCA NON INFORMATA ####################

def breadth_first_graph_search(problem):
    """[Figura 3.11] Ricerca in ampiezza su grafo. Il goal test si fa quando il
    nodo viene generato. Trova la soluzione con il minor numero di azioni."""
    node = Node(problem.initial)
    if problem.goal_test(node.state):
        return node
    frontier = deque([node])
    in_frontier = {node.state}
    explored = set()
    while frontier:
        node = frontier.popleft()
        in_frontier.discard(node.state)
        explored.add(node.state)
        for child in node.expand(problem):
            if child.state not in explored and child.state not in in_frontier:
                if problem.goal_test(child.state):
                    return child
                frontier.append(child)
                in_frontier.add(child.state)
    return None


def best_first_graph_search(problem, f):
    """Espande per primo il nodo con f(n) minore. Se nella frontiera c'è già lo
    stesso stato con f maggiore, viene sostituito (come in AIMA)."""
    counter = itertools.count()  # spareggio: a parità di f vince il primo inserito
    node = Node(problem.initial)
    best_f = {node.state: f(node)}
    frontier = [(best_f[node.state], next(counter), node)]
    explored = set()
    while frontier:
        f_node, _, node = heapq.heappop(frontier)
        if node.state in explored or f_node > best_f.get(node.state, float("inf")):
            continue  # voce superata da un nodo migliore con lo stesso stato
        del best_f[node.state]
        if problem.goal_test(node.state):
            return node
        explored.add(node.state)
        for child in node.expand(problem):
            if child.state in explored:
                continue
            f_child = f(child)
            if f_child < best_f.get(child.state, float("inf")):
                best_f[child.state] = f_child
                heapq.heappush(frontier, (f_child, next(counter), child))
    return None


def uniform_cost_search(problem):
    """[Figura 3.14] Ricerca a costo uniforme: f(n) = g(n). Non informata e ottima."""
    return best_first_graph_search(problem, lambda node: node.path_cost)


#################### RICERCA INFORMATA ####################

def greedy_best_first_graph_search(problem, h=None):
    """Greedy best-first: f(n) = h(n). Veloce ma non garantisce l'ottimo."""
    h = h or problem.h
    return best_first_graph_search(problem, h)


def astar_search(problem, h=None):
    """A*: f(n) = g(n) + h(n). Ottima se h è ammissibile (e, nella versione su
    grafo, consistente)."""
    h = h or problem.h
    return best_first_graph_search(problem, lambda node: node.path_cost + h(node))
