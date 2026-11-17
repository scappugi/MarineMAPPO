from dataclasses import dataclass, field
import math

from src.robots.sensor import MarineSensor

DIRECTIONS = {
    0: (0, 0),  # Fermo
    1: (0, 1),  # Nord
    2: (1, 1),  # Nord-Est
    3: (1, 0),  # Est
    4: (1, -1),  # Sud-Est
    5: (0, -1),  # Sud
    6: (-1, -1),  # Sud-Ovest
    7: (-1, 0),  # Ovest
    8: (-1, 1)  # Nord-Ovest
}



@dataclass
class MarineRobot:
    """
    Rappresenta un robot marino simulato.

    Il robot possiede:
    - un identificativo
    - una posizione in coordinate reali
    - un sensore
    - la propria ultima osservazione

    Non decide autonomamente dove muoversi.
    """

    robot_id: int

    x: float
    y: float

    sensor: MarineSensor

    last_observation: object = field(
        default=None,
        init=False,
        repr=False
    )

    last_sample_time: float | None = field(
        default=None,
        init=False
    )

    def reset(self, x, y):
        """
        Riposiziona il robot all'inizio
        di un nuovo episodio.
        """

        self.set_position(x, y)

        self.last_observation = None
        self.last_sample_time = None

    def set_position(self, x, y):
        """
        Aggiorna la posizione del robot.

        Da chiamare soltanto dopo che l'ambiente
        ha verificato la validità del movimento.
        """

        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Coordinate non valide.")

        self.x = float(x)
        self.y = float(y)

    def sense(self, loader, time_seconds):
        """
        Esegue un campionamento sensoriale
        nella posizione corrente del robot.
        """

        observation = self.sensor.observe(
            loader=loader,
            robot_x=self.x,
            robot_y=self.y,
            time_seconds=time_seconds
        )

        self.last_observation = observation
        self.last_sample_time = float(time_seconds)

        return observation

    def get_position(self):
        """Restituisce la posizione attuale."""
        return self.x, self.y

    def compute_next_position(
            self,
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
            return float(self.x), float(self.y)

        # Normalizziamo la direzione per non andare più veloci in diagonale
        length = math.sqrt(dx ** 2 + dy ** 2)

        dx = dx / length
        dy = dy / length

        # Distanza percorsa in questo intervallo
        distance = speed_mps * dt_seconds

        # Nuova posizione proposta
        new_x = self.x + dx * distance
        new_y = self.y + dy * distance

        return float(new_x), float(new_y)
