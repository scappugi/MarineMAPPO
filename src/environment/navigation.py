
import math
import numpy as np


class NavigationMap:
    """
    Gestisce la geometria navigabile dell'ambiente.

    Usa i NaN del NetCDF per individuare
    le celle non navigabili.

    Non impedisce la scelta delle azioni:
    verifica soltanto le collisioni.
    """

    def __init__(self, loader, path_step_m=2.5):

        # Coordinate della griglia
        self.x = loader.x
        self.y = loader.y

        # Leggiamo una mappa della concentrazione
        frame = loader.get_concentration_frame(0) # le celle NaN dovrbebero essere uguali per ogni frame

        # True = acqua, False = zona non navigabile
        self.water_mask = np.isfinite(frame)

        # Distanza tra i punti usati per controllare una traiettoria
        self.path_step_m = float(path_step_m)

        if (
            not math.isfinite(self.path_step_m)
            or self.path_step_m <= 0
        ):
            raise ValueError(
                "Il passo di controllo deve essere positivo."
            )

    def is_water(self, x, y):
        """
        Controlla se una posizione è in acqua.

        Restituisce True oppure False.
        """

        if not math.isfinite(x) or not math.isfinite(y):
            return False

        # Fuori dalla griglia = non navigabile
        if (
            x < self.x.min() or x > self.x.max()
            or y < self.y.min() or y > self.y.max()
        ):
            return False

        # Troviamo la cella più vicina
        ix = int(np.argmin(np.abs(self.x - x)))
        iy = int(np.argmin(np.abs(self.y - y)))

        return bool(self.water_mask[iy, ix]) 

    def path_collides(self, x0, y0, x1, y1):
        """
        Verifica se una traiettoria attraversa
        una zona non navigabile.

        Restituisce:
            True  -> collisione
            False -> percorso libero
        """

        distance = math.hypot(x1 - x0, y1 - y0)

        # Dividiamo il percorso in piccoli tratti
        num_steps = max(
            1,
            math.ceil(distance / self.path_step_m)
        )

        # Controlliamo i punti lungo il percorso
        for i in range(num_steps + 1):

            alpha = i / num_steps

            x = x0 + alpha * (x1 - x0)
            y = y0 + alpha * (y1 - y0)

            if not self.is_water(x, y):
                return True

        return False
