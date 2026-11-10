from dataclasses import dataclass, field
import math

from src.robots.sensor import MarineSensor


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
