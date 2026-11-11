
from pathlib import Path

import numpy as np


class EpisodeRecorder:
    """
    Registra i dati di un episodio.

    Non salva le mappe di concentrazione:
    quelle saranno rilette dai NetCDF.
    """

    def __init__(self):
        self.times = []
        self.positions = []
        self.actions = []
        self.rewards = []
        self.collisions = []

    def start(self, time_seconds, robots):
        """
        Inizia una nuova registrazione.
        Salva anche le posizioni iniziali.
        """

        self.times = [float(time_seconds)]

        self.positions = [
            self.get_positions(robots)
        ]

        self.actions = []
        self.rewards = []
        self.collisions = []

    def get_positions(self, robots):
        """Restituisce le posizioni dei robot."""

        return [
            [robot.x, robot.y]
            for robot in robots
        ]

    def record_step(
        self,
        time_seconds,
        robots,
        actions,
        reward,
        collisions
    ):
        """Registra un passo completato."""

        self.times.append(float(time_seconds))

        self.positions.append(
            self.get_positions(robots)
        )

        self.actions.append(list(actions))
        self.rewards.append(float(reward))
        self.collisions.append(list(collisions))

    def save(self, path, source_id, wind_id):
        """
        Salva l'episodio in un file NumPy .npz.
        """

        if not self.times:
            raise RuntimeError(
                "Nessun episodio registrato."
            )

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            path,
            times=np.array(self.times),
            positions=np.array(self.positions),
            actions=np.array(self.actions),
            rewards=np.array(self.rewards),
            collisions=np.array(self.collisions),
            source_id=int(source_id),
            wind_id=str(wind_id)
        )

        print(f"Episodio salvato in: {path}")
