
# src/environment/reward.py


def compute_team_reward(
    success: bool,
    collision_count: int,
    new_cells: int,
) -> float:
    """
    Calcola il reward condiviso dalla squadra.

    Premia:
    - rilevamento dell'inquinante;
    - osservazione di nuove celle.

    Penalizza:
    - ogni passo di simulazione;
    - collisioni.
    """

    # Penalità temporale
    reward = -0.01

    # Penalità collisioni
    reward -= 5.0 * collision_count

    # Bonus esplorazione
    exploration_bonus = min(
        0.01 * new_cells,
        0.2
    )

    reward += exploration_bonus

    # Premio per il rilevamento
    if success:
        reward += 100.0

    return float(reward)
