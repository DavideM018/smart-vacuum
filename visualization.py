import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, rcParams

# Impostazione del font per la visualizzazione delle emoji (solo Windows).
# Sugli altri sistemi il font non c'è: il robot viene disegnato con una lettera.
emoji_font_path = r'C:\WINDOWS\Fonts\SEGUIEMJ.TTF'
EMOJI_DISPONIBILI = os.path.exists(emoji_font_path)
if EMOJI_DISPONIBILI:
    rcParams['font.family'] = font_manager.FontProperties(fname=emoji_font_path).get_name()

#################### GENERAZIONE IMMAGINI ####################


def generate_grid_images(grid, actions, initial_robot_position):

    # Genera e visualizza una sequenza di immagini della griglia che mostrano lo stato aggiornato dopo ogni azione del robot.
    # La prossima immagine appare solo quando la finestra corrente viene chiusa.

    # :param grid: Array 1D che rappresenta lo stato della griglia iniziale (es. ["S", "D", "X", "C", ...]).
    # :param actions: Lista delle azioni calcolate (es. ["right", "clean", "down"]).
    # :param initial_robot_position: Indice della posizione iniziale del robot.

    current_grid = grid.copy()
    robot_position = initial_robot_position
    n = int(np.sqrt(len(grid)))  # Calcola la dimensione della griglia (es. 3x3)

    # Colori associati agli stati
    color_map = {
        "S": "green",       # Posizione iniziale
        "F": "green",       # Posizione finale
        "C": "white",       # Celle pulite
        "X": "red",         # Celle inaccessibili
        "D": "blue",        # Celle sporche
        "V": "yellow"       # Celle molto sporche
    }

    def get_cell_color(cell):

        # Restituisce il colore associato a uno stato specifico della cella.
        return color_map[cell]

    def draw_state(robot_position, action=None, step=0):

        # Disegna e mostra lo stato corrente della griglia con colori e emoji aggiornate.
        # :param robot_position: Posizione corrente del robot (indice 1D).
        # :param action: Azione compiuta dal robot (es. "right", "clean").
        # :param step: Numero dello step corrente.

        grid_2d = np.array(current_grid).reshape((n, n)) # Converto la griglia in un array 2D per la visualizzazione

        fig, ax = plt.subplots(figsize=(6, 6)) # Creo una figura quadrata per la griglia

        ax.set_xticks(np.arange(-0.5, n, 1))    # Linee verticali della griglia
        ax.set_yticks(np.arange(-0.5, n, 1))    # Linee orizzontali della griglia
        ax.grid(color='gray', linestyle='-', linewidth=1)
        ax.set_xticklabels([]) # Rimuov i valori degli assi x
        ax.set_yticklabels([]) # Rimuov i valori degli assi y

        # Riempimento delle celle con i colori
        for i in range(n):
            for j in range(n):
                cell = grid_2d[i, j] # Stato della cella
                color = get_cell_color(cell) # Colore associato
                rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor='gray') # Disegno il rettangolo
                ax.add_patch(rect) # Aggiungo il rettangolo alla figura
                ax.text(j, i, cell, ha='center', va='center', fontsize=18, color='black') # Mostra la lettera centrata

        # Posizione del robot con emoji spostata leggermente in basso
        robot_x, robot_y = divmod(robot_position, n) # Converte la posizione 1D in coordinate 2D
        emoji_y_offset = 0.2  # Offset verticale per spostare l'emoji in basso

        # Determino l'emoji da visualizzare
        if action == "clean":
            emoji = "🧹" if EMOJI_DISPONIBILI else "*"  # Emoji della scopa
        else:
            emoji = "🤖" if EMOJI_DISPONIBILI else "R"  # Emoji del robot

        # Disegna l'emoji leggermente spostata in basso
        ax.text(robot_y, robot_x + emoji_y_offset, emoji, ha='center', va='center', fontsize=25)

        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(-0.5, n - 0.5)
        ax.invert_yaxis()

        plt.title(f"Step {step}: {action}" if action else "Stato Iniziale")
        # plt.pause(1.5)
        # plt.close()
        plt.show()  # Mostra l'immagine e attende la chiusura della finestra

    # Disegna e visualizza lo stato iniziale
    draw_state(robot_position, step = 0)

    # Genera e visualizza le immagini per ogni azione
    for step, action in enumerate(actions, start=1):
        if action == "clean":
            if current_grid[robot_position] == "D":
                current_grid[robot_position] = "C"
            elif current_grid[robot_position] == "V":
                current_grid[robot_position] = "D"
        elif action == "right":
            robot_position += 1
        elif action == "left":
            robot_position -= 1
        elif action == "up":
            robot_position -= n
        elif action == "down":
            robot_position += n

        # Disegna e visualizza lo stato corrente
        draw_state(robot_position, action=action, step=step)