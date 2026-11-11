import math


# Direzioni disponibili: (spostamento X, spostamento Y)
# X positivo = Est
# Y positivo = Nord


# il numero indica l' azione scelta dal robot:
DIRECTIONS = {
    0: (0, 0),    # Fermo
    1: (0, 1),    # Nord
    2: (1, 1),    # Nord-Est
    3: (1, 0),    # Est
    4: (1, -1),   # Sud-Est
    5: (0, -1),   # Sud
    6: (-1, -1),  # Sud-Ovest
    7: (-1, 0),   # Ovest
    8: (-1, 1)    # Nord-Ovest
}


def compute_next_position(
    x,
    y,
    action,
    speed_mps=1.0,
    dt_seconds=10.0
):
    """
    Calcola la nuova posizione proposta del robot.

    x, y: posizione attuale in metri
    action: numero da 0 a 8
    speed_mps: velocità in metri/secondo
    dt_seconds: tempo simulato del movimento

    Restituisce:
        new_x, new_y
    """

    # Controlliamo che l'azione esista
    if action not in DIRECTIONS:
        raise ValueError(
            f"Azione non valida: {action}"
        )

    if (
        not math.isfinite(speed_mps)
        or not math.isfinite(dt_seconds)
        or speed_mps < 0
        or dt_seconds <= 0
    ):
        raise ValueError(
            "Velocità o intervallo temporale non validi."
        )

    # Recuperiamo la direzione scelta
    dx, dy = DIRECTIONS[action]

    # Se il robot resta fermo
    if action == 0:
        return float(x), float(y)

    # Normalizziamo la direzione per non andare più veloci in diagonale
    length = math.sqrt(dx**2 + dy**2)

    dx = dx / length
    dy = dy / length

    # Distanza percorsa in questo intervallo
    distance = speed_mps * dt_seconds

    # Nuova posizione proposta
    new_x = x + dx * distance
    new_y = y + dy * distance

    return float(new_x), float(new_y)
