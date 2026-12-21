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


def albero_minimo(posizioni, distanze):

    # Costo dell'albero di copertura minimo (algoritmo di Prim) che collega le stanze indicate.
    # Raises: KeyError se due stanze non sono collegate.

    posizioni = list(posizioni)
    da_collegare = {p: distanze[posizioni[0]][p] for p in posizioni[1:]}
    costo = 0
    while da_collegare:
        vicina = min(da_collegare, key=da_collegare.get)
        costo += da_collegare.pop(vicina)
        for p in da_collegare:
            da_collegare[p] = min(da_collegare[p], distanze[vicina][p])
    return costo


def coordinate(position, grid_size):

    # Indice 1D -> (riga, colonna) numerate da 1, per i messaggi all'utente.
    riga, colonna = divmod(position, grid_size)
    return riga + 1, colonna + 1


def costo_pulizia(grid):

    # Costo delle pulizie che restano da fare: una clean per ogni D, due per ogni V.
    return COSTO_PULIZIA * sum(1 if cell == DIRTY else 2 for cell in grid if cell in (DIRTY, VERY_DIRTY))


#################### DOMINIO SMART VACUUM ####################

class SmartVacuum(Problem):

    # Rappresentazione dello stato: tupla (griglia, posizione_robot)
    #   - griglia: tupla di lettere lunga N*N, letta riga per riga
    #   - posizione_robot: indice della stanza in cui si trova il robot
    # La tupla è immutabile e hashable, come richiesto dagli algoritmi di AIMA.

#################### __INIT__ ####################

    def __init__(self, lettere_predette, array_goal, grid_size, pulizia_immediata=True):

        # Arguments:
        #     lettere_predette: Stato iniziale della griglia (lista di lettere).
        #     array_goal: Stato goal della griglia (lista di lettere).
        #     grid_size: Dimensione N della griglia N x N.
        #     pulizia_immediata: se True, in una stanza sporca l'unica azione possibile è clean
        #         (vedi actions). False riproduce la versione precedente, per i confronti.

        if len(lettere_predette) != grid_size * grid_size:
            raise ValueError(f"La griglia ha {len(lettere_predette)} stanze, ne servono {grid_size}x{grid_size}.")

        robot_iniziale = find_position(lettere_predette, START)
        robot_finale = find_position(array_goal, FINISH)

        self.grid_size = grid_size
        self.pulizia_immediata = pulizia_immediata
        self._alberi = {}  # stanze sporche -> costo dell'albero minimo (usato dall'euristica)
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
        #
        # Pulizia immediata: se la stanza corrente è sporca, l'unica azione è clean.
        # Non si perde l'ottimo: ogni piano contiene le stesse azioni clean, e anticiparle alla
        # prima visita della stanza non cambia né i movimenti né il costo. Così però la ricerca
        # non esplora più i piani "passo ora e pulisco dopo", che sono la grande maggioranza.

        grid, robot_position = state
        if self.pulizia_immediata and grid[robot_position] in (DIRTY, VERY_DIRTY):
            return ['clean']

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

        # Il costo di pulizia è lo stesso in ogni piano: conta solo l'ordine in cui visitare le
        # stanze sporche, cioè un problema del commesso viaggiatore con arrivo in F.
        # L'euristica è la somma di due parti:
        #
        # 1) Pulizia residua: 3 per ogni D, 6 per ogni V. Va pagata comunque.
        #
        # 2) Movimenti residui: dist(robot, stanza sporca più vicina) + albero di copertura
        #    minimo che collega le stanze sporche e F.
        #
        # Ammissibilità: il robot deve prima raggiungere una stanza sporca (almeno la più vicina),
        # poi percorrere un cammino che tocca tutte le altre e finisce in F. Quel cammino è un
        # albero di copertura, quindi non può costare meno di quello minimo.
        #
        # Consistenza: un movimento cambia la distanza dalla stanza più vicina al più di 1 (= costo
        # del passo) e non cambia l'albero. Una clean abbassa la pulizia residua di 3 (= costo della
        # clean); se la stanza d diventa C, l'albero senza d più il tratto da d alla stanza rimasta
        # più vicina collega ancora tutto, quindi i movimenti stimati non possono diminuire.

        grid, robot_position = node.state
        sporche = tuple(i for i, cell in enumerate(grid) if cell in (DIRTY, VERY_DIRTY))
        distanze_robot = self.distanze[robot_position]
        try:
            if not sporche:
                return distanze_robot[self.robot_finale] * COSTO_MOVIMENTO
            if sporche not in self._alberi:
                self._alberi[sporche] = albero_minimo(sporche + (self.robot_finale,), self.distanze)
            movimenti = min(distanze_robot[d] for d in sporche) + self._alberi[sporche]
        except KeyError:
            return float('inf')  # una stanza sporca o F non è raggiungibile

        return costo_pulizia(grid) + movimenti * COSTO_MOVIMENTO

#################### CONTROLLO DI RAGGIUNGIBILITÀ ####################

    def stanze_irraggiungibili(self):

        # Stanze che il robot deve raggiungere (sporche e F) ma che sono isolate dalle X.
        # Returns: lista di (posizione, lettera). Lista vuota se il problema è risolvibile.

        grid, robot_position = self.initial
        raggiungibili = self.distanze[robot_position]
        return [(i, cell) for i, cell in enumerate(grid)
                if cell in (DIRTY, VERY_DIRTY, FINISH) and i not in raggiungibili]


#################### EURISTICHE PRECEDENTI (per confronto) ####################

def heuristic_tragitto(problem):

    # Seconda versione: pulizia residua + il tragitto più lungo che il robot non può evitare,
    # max su ogni stanza sporca d di dist(robot, d) + dist(d, F). È ammissibile e consistente,
    # ma guarda una sola stanza alla volta, quindi stima meno dell'albero minimo.

    distanze_finale = problem.distanze[problem.robot_finale]

    def h(node):
        grid, robot_position = node.state
        distanze_robot = problem.distanze[robot_position]
        sporche = [i for i, cell in enumerate(grid) if cell in (DIRTY, VERY_DIRTY)]
        try:
            tragitto = max((distanze_robot[d] + distanze_finale[d] for d in sporche),
                           default=distanze_robot[problem.robot_finale])
        except KeyError:
            return float('inf')
        return costo_pulizia(grid) + tragitto * COSTO_MOVIMENTO

    return h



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


def crea_problema(lettere_predette, grid_size, pulizia_immediata=True):

    # Crea il problema dallo stato iniziale letto dall'immagine: nello stato goal le D e le V diventano C.
    array_goal = [CLEAN if lettera in (DIRTY, VERY_DIRTY) else lettera for lettera in lettere_predette]
    return SmartVacuum(lettere_predette, array_goal, grid_size, pulizia_immediata), array_goal
