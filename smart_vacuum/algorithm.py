import time

from .aima_search import (InstrumentedProblem, breadth_first_graph_search, uniform_cost_search,
                         greedy_best_first_graph_search, astar_search)


#################### ALGORITMI DISPONIBILI ####################

# Nome -> (funzione di ricerca, tipo). Le funzioni informate usano l'euristica problem.h.
ALGORITMI = {
    "BFS": (breadth_first_graph_search, "non informata"),
    "UCS": (uniform_cost_search, "non informata"),
    "Greedy": (greedy_best_first_graph_search, "informata"),
    "A*": (astar_search, "informata"),
}


class LimiteNodiRaggiunto(Exception):
    pass


class ProblemaConLimite(InstrumentedProblem):

    # Come InstrumentedProblem, ma interrompe la ricerca dopo un numero massimo di nodi espansi.
    # Serve nelle statistiche per classificare come "irrisolti" i problemi troppo grandi.

    def __init__(self, problem, limite_nodi):
        super().__init__(problem)
        self.limite_nodi = limite_nodi

    def actions(self, state):
        if self.limite_nodi is not None and self.succs >= self.limite_nodi:
            raise LimiteNodiRaggiunto()
        return super().actions(state)


def risolvi(problem, nome_algoritmo, h=None, limite_nodi=None):

    # Esegue un algoritmo di ricerca e raccoglie le statistiche.
    # Arguments:
    #     problem: istanza di SmartVacuum.
    #     nome_algoritmo: una chiave di ALGORITMI.
    #     h: euristica alternativa (solo per gli algoritmi informati), es. quella originale.
    #     limite_nodi: numero massimo di nodi espansi (None = nessun limite).
    # Returns: dizionario con azioni, costo, nodi espansi, stati generati, tempo ed esito
    #          ("risolto", "senza soluzione" oppure "limite raggiunto").

    funzione, _ = ALGORITMI[nome_algoritmo]
    strumentato = ProblemaConLimite(problem, limite_nodi)

    inizio = time.perf_counter()
    try:
        if h is not None and nome_algoritmo in ("Greedy", "A*"):
            nodo = funzione(strumentato, h)
        else:
            nodo = funzione(strumentato)
        esito = "risolto" if nodo else "senza soluzione"
    except LimiteNodiRaggiunto:
        nodo, esito = None, "limite raggiunto"
    durata = time.perf_counter() - inizio

    return {
        "algoritmo": nome_algoritmo,
        "azioni": nodo.solution() if nodo else None,
        "costo": nodo.path_cost if nodo else None,
        "nodi_espansi": strumentato.succs,
        "stati_generati": strumentato.states,
        "tempo": durata,
        "esito": esito,
    }


def show_solution(risultato):

    # Stampa il piano trovato. Non termina il programma se la soluzione non esiste.
    if risultato["azioni"] is None:
        print("Nessuna soluzione trovata.")
        return
    for step, action in enumerate(risultato["azioni"], start=1):
        print(f"{step}: {action}")
