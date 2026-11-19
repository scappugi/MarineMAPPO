import numpy as np
import torch
import torch.nn.functional as F

class ObservationNormalizer:
    """
    Normalizza gli input fisici di Actor e Critic.

    I dati originali di MarineEnvironment,
    ExplorationMap e NetCDF non vengono modificati.

    I tre parametri di scala devono essere
    determinati sui dati di addestramento.
    """

    def __init__(
        self,
        concentration_scale,
        current_scale,
        wind_scale
    ):
        scales = [
            concentration_scale,
            current_scale,
            wind_scale
        ]

        if not all(
            np.isfinite(s) and s > 0
            for s in scales
        ):
            raise ValueError(
                "Le scale devono essere positive e finite."
            )

        self.concentration_scale = float(
            concentration_scale
        )
        self.current_scale = float(
            current_scale
        )
        self.wind_scale = float(
            wind_scale
        )

    def actor(self, maps, numeric):
        """
        maps:    (6, Y, X)
        numeric: (N, 4)

        Restituisce gli stessi array,
        ma con i valori fisici normalizzati.
        """

        maps = np.array(
            maps, dtype=np.float32, copy=True
        )

        numeric = np.array(
            numeric, dtype=np.float32, copy=True
        )

        if maps.ndim != 3 or maps.shape[0] != 6:
            raise ValueError("Mappe Actor non valide.")

        if numeric.ndim != 2 or numeric.shape[1] != 4:
            raise ValueError("Input numerici Actor non validi.")

        # Canale 0: concentrazione misurata
        maps[0] /= self.concentration_scale

        # Canali 1 e 2: correnti U e V misurate
        maps[1:3] /= self.current_scale

        # Gli altri canali rimangono invariati:
        # 3: heatmap
        # 4: posizioni robot
        # 5: ostacoli conosciuti

        # Le coordinate X/Y sono già in [0, 1].
        # Normalizziamo soltanto il vento.
        numeric[:, 2:4] /= self.wind_scale

        if not (
            np.all(np.isfinite(maps))
            and np.all(np.isfinite(numeric))
        ):
            raise ValueError("Input Actor non finiti.")

        return maps, numeric

    def critic(self, maps, numeric):
        """
        maps:    (6, Y, X)
        numeric: (2,)

        Normalizzazione dello stato globale.
        """

        maps = np.array(
            maps, dtype=np.float32, copy=True
        )

        numeric = np.array(
            numeric, dtype=np.float32, copy=True
        )

        if maps.ndim != 3 or maps.shape[0] != 6:
            raise ValueError("Mappe Critic non valide.")

        if numeric.shape != (2,):
            raise ValueError("Input numerici Critic non validi.")

        # Stesse scale utilizzate dall'Actor.
        maps[0] /= self.concentration_scale
        maps[1:3] /= self.current_scale

        # Gli altri canali non cambiano:
        # 3: heatmap
        # 4: posizioni robot
        # 5: maschera terra/mare

        numeric /= self.wind_scale

        if not (
            np.all(np.isfinite(maps))
            and np.all(np.isfinite(numeric))
        ):
            raise ValueError("Input Critic non finiti.")

        return maps, numeric
