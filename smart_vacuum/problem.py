from collections import deque

from .aima_search import Problem
from .config import (START, FINISH, CLEAN, DIRTY, VERY_DIRTY, OBSTACLE,
                    COSTO_MOVIMENTO, COSTO_PULIZIA)


#################### FUNZIONI DI SUPPORTO ####################

def find_position(array, target):

    # Arguments:
    #     array: Lista unidimensionale che rappresenta la griglia.
    #     target: Lettera da trovare (es. 'S' o 'F').
    # Returns: L'indice della lettera trovata.
    # Raises: ValueError: Se il target non è presente o appare più di una volta.

    occurrences = [i for i, val in enumerate(array) if val == target]
    if len(occurrences) != 1:
        raise ValueError(f"La griglia deve contenere esattamente una '{target}', "
                         f"trovate {len(occurrences)}.")
    return occurrences[0]


def vicini(position, grid_size):

    # Restituisce le coppie (azione, nuova posizione) dei movimenti che restano dentro la griglia.
    riga, colonna = divmod(position, grid_size)
    mosse = []
    if colonna < grid_size - 1:
        mosse.append(('right', position + 1))
    if colonna > 0:
        mosse.append(('left', position - 1))
    if riga > 0:
        mosse.append(('up', position - grid_size))
    if riga < grid_size - 1:
        mosse.append(('down', position + grid_size))
    return mosse


def distanze_da(origine, grid, grid_size):

    # Distanza minima (numero di passi) da origine a ogni stanza raggiungibile, aggirando le X.
    # Calcolata con una visita in ampiezza sulla griglia.
    # Returns: dizionario {posizione: distanza}. Le stanze irraggiungibili non compaiono.

    distanze = {origine: 0}
    coda = deque([origine])
    while coda:
        corrente = coda.popleft()
        for _, vicino in vicini(corrente, grid_size):
            if grid[vicino] != OBSTACLE and vicino not in distanze:
                distanze[vicino] = distanze[corrente] + 1
                coda.append(vicino)
    return distanze


def coordinate(position, grid_size):

    # Indice 1D -> (riga, colonna) numerate da 1, per i messaggi all'utente.
    riga, colonna = divmod(position, grid_size)
    return riga + 1, colonna + 1


#################### DOMINIO SMART VACUUM ####################

class SmartVacuum(Problem):

    # Rappresentazione dello stato: tupla (griglia, posizione_robot)
    #   - griglia: tupla di lettere lunga N*N, letta riga per riga
    #   - posizione_robot: indice della stanza in cui si trova il robot
    # La tupla è immutabile e hashable, come richiesto dagli algoritmi di AIMA.

#################### __INIT__ ####################

    def __init__(self, lettere_predette, array_goal, grid_size):

        # Arguments:
        #     lettere_predette: Stato iniziale della griglia (lista di lettere).
        #     array_goal: Stato goal della griglia (lista di lettere).
        #     grid_size: Dimensione N della griglia N x N.

        if len(lettere_predette) != grid_size * grid_size:
            raise ValueError(f"La griglia ha {len(lettere_predette)} stanze, ne servono {grid_size}x{grid_size}.")

        robot_iniziale = find_position(lettere_predette, START)
        robot_finale = find_position(array_goal, FINISH)

        self.grid_size = grid_size
        self.robot_finale = robot_finale
        initial_state = (tuple(lettere_predette), robot_iniziale)
        goal_state = (tuple(array_goal), robot_finale)

        # Le X non cambiano mai: precalcolo le distanze minime tra tutte le stanze accessibili.
        # Servono all'euristica e al controllo di raggiungibilità.
        self.distanze = {
            pos: distanze_da(pos, lettere_predette, grid_size)
            for pos, cella in enumerate(lettere_predette) if cella != OBSTACLE
        }

        super().__init__(initial_state, goal_state)

    # Alias mantenuti per compatibilità con il resto del progetto
    @property
    def initial_state(self):
        return self.initial

    @property
    def goal_state(self):
        return self.goal

#################### ACTIONS ####################

    def actions(self, state):

        # Azioni possibili nello stato corrente:
        #   - right, left, up, down: solo verso stanze adiacenti, dentro la griglia e non X
        #   - clean: solo se la stanza corrente, nello stato corrente, è D o V

        grid, robot_position = state
        possible_actions = [azione for azione, vicino in vicini(robot_position, self.grid_size)
                            if grid[vicino] != OBSTACLE]

        if grid[robot_position] in (DIRTY, VERY_DIRTY):
            possible_actions.append('clean')

        return possible_actions

#################### RESULT ####################

    def result(self, state, action):

        # Nuovo stato dopo aver applicato l'azione. Lo stato di partenza non viene modificato.

        grid, robot_position = state

        if action == 'clean':
            nuova_griglia = list(grid)
            if grid[robot_position] == DIRTY:
                nuova_griglia[robot_position] = CLEAN
            elif grid[robot_position] == VERY_DIRTY:
                nuova_griglia[robot_position] = DIRTY  # una stanza V va pulita due volte
            return tuple(nuova_griglia), robot_position

        spostamento = {'right': 1, 'left': -1, 'up': -self.grid_size, 'down': self.grid_size}
        return grid, robot_position + spostamento[action]

#################### GOAL_TEST ####################

    def goal_test(self, state):

        # Goal: nessuna stanza D o V e robot nella stanza F.
        grid, robot_position = state
        if robot_position != self.robot_finale:
            return False
        return not any(cell in (DIRTY, VERY_DIRTY) for cell in grid)

#################### PATH_COST ####################

    def path_cost(self, current_cost, state1, action, state2):

        # Movimento: COSTO_MOVIMENTO (1). Pulizia: COSTO_PULIZIA (3) per ogni azione clean.
        if action == 'clean':
            return current_cost + COSTO_PULIZIA
        return current_cost + COSTO_MOVIMENTO

#################### EURISTICA ####################

    def h(self, node):

        # Euristica ammissibile e consistente, somma di due parti:
        #
        # 1) Pulizia residua: ogni D richiede ancora una clean, ogni V due.
        #    Questo costo va pagato comunque, quindi non è mai sovrastimato.
        #
        # 2) Tragitto minimo obbligato: per ogni stanza sporca d il robot deve almeno
        #    andare da dove si trova fino a d e poi da d fino a F. Il massimo di
        #    dist(robot, d) + dist(d, F) su tutte le stanze sporche è quindi un limite
        #    inferiore ai movimenti che restano. Se non ci sono stanze sporche resta
        #    dist(robot, F). Le distanze aggirano le X.
        #
        # Consistenza: un movimento cambia ogni distanza al più di 1 (= costo del passo);
        # una clean riduce la parte 1 di esattamente 3 (= costo della clean) e non può
        # ridurre la parte 2, perché per la stanza in cui si trova il robot vale
        # dist(robot, d) + dist(d, F) = dist(robot, F), che è il minimo possibile.

        grid, robot_position = node.state
        distanze_robot = self.distanze[robot_position]
        distanze_finale = self.distanze[self.robot_finale]

        pulizie_residue = sum(1 if cell == DIRTY else 2 for cell in grid if cell in (DIRTY, VERY_DIRTY))
        costo_pulizia = pulizie_residue * COSTO_PULIZIA

        sporche = [i for i, cell in enumerate(grid) if cell in (DIRTY, VERY_DIRTY)]
        try:
            if sporche:
                tragitto = max(distanze_robot[d] + distanze_finale[d] for d in sporche)
            else:
                tragitto = distanze_robot[self.robot_finale]
        except KeyError:
            return float('inf')  # una stanza sporca o F non è raggiungibile

        return costo_pulizia + tragitto * COSTO_MOVIMENTO

#################### CONTROLLO DI RAGGIUNGIBILITÀ ####################

    def stanze_irraggiungibili(self):

        # Stanze che il robot deve raggiungere (sporche e F) ma che sono isolate dalle X.
        # Returns: lista di (posizione, lettera). Lista vuota se il problema è risolvibile.

        grid, robot_position = self.initial
        raggiungibili = self.distanze[robot_position]
        return [(i, cell) for i, cell in enumerate(grid)
                if cell in (DIRTY, VERY_DIRTY, FINISH) and i not in raggiungibili]


#################### EURISTICA ORIGINALE (per confronto nella relazione) ####################

def heuristic_originale(problem):

    # Euristica della prima versione del progetto, mantenuta solo per confrontarla nelle statistiche.
    # Somma le distanze di Manhattan dal robot a TUTTE le stanze sporche: conta più volte lo stesso
    # tragitto, quindi può sovrastimare il costo reale (non è ammissibile) e A* può perdere l'ottimo.

    n = problem.grid_size
    goal_position = problem.robot_finale

    def h(node):
        grid, robot_position = node.state
        dirty_cells = [i for i, cell in enumerate(grid) if cell in (DIRTY, VERY_DIRTY)]
        distance_to_dirty = sum(abs(robot_position % n - c % n) + abs(robot_position // n - c // n)
                                for c in dirty_cells)
        distance_to_goal = (abs(robot_position % n - goal_position % n)
                            + abs(robot_position // n - goal_position // n))
        return distance_to_dirty + distance_to_goal + len(dirty_cells)

    return h


def crea_problema(lettere_predette, grid_size):

    # Crea il problema dallo stato iniziale letto dall'immagine: nello stato goal le D e le V diventano C.
    array_goal = [CLEAN if lettera in (DIRTY, VERY_DIRTY) else lettera for lettera in lettere_predette]
    return SmartVacuum(lettere_predette, array_goal, grid_size), array_goal
