#################### VARIABILI GLOBALI  ####################

START = "S"         # Posizione iniziale del robot
FINISH = "F"        # Posizione finale del robot
CLEAN = "C"         # Stanza pulita
DIRTY = "D"         # Stanza sporca
VERY_DIRTY = "V"    # Stanza molto sporca
OBSTACLE = "X"      # Stanza inaccessibile
VUOTA = "?"         # Cella in cui non è scritto niente (non è una stanza valida)
ESTRANEA = "*"      # Cella con una lettera che non è nessuna delle sei (classe "altro" della rete)

# Lettere riconosciute dalla rete, nell'ordine delle sue uscite.
# La rete ha una settima uscita, dopo queste: "altro", per qualsiasi altra lettera.
LETTERE = ['C', 'D', 'F', 'S', 'V', 'X']

#################### COSTI DELLE AZIONI ####################

COSTO_MOVIMENTO = 1  # Costo di un passo verso una stanza adiacente
COSTO_PULIZIA = 3    # Costo di una singola azione "clean"
                     # (una stanza V richiede due pulizie: V -> D -> C)
