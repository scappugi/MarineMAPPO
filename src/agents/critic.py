
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class CriticObservation:
    """
    Input del Critic centralizzato.

    maps:
        6 mappe globali, shape (6, 251, 301).

    numeric:
        Vento U e V, shape (2,).
    """

    maps: np.ndarray
    numeric: np.ndarray


def build_critic_observation(env, wind_u, wind_v):
    """
    Costruisce lo stato centralizzato del Critic.

    Usa informazioni globali reali, disponibili
    nel simulatore soltanto durante il training.
    """

    loader = env.loader
    t = env.time_seconds

    # ----------------------------------------
    # 1. Concentrazione globale al tempo t
    # ----------------------------------------

    concentration = loader.get_concentration_map(t)

    # ----------------------------------------
    # 2. Correnti globali al tempo t
    # ----------------------------------------

    u = loader.get_map("u", t)
    v = loader.get_map("v", t)

    # ----------------------------------------
    # 3. Mappe condivise dei robot
    # ----------------------------------------

    shared_maps = env.get_shared_maps()

    exploration = shared_maps[3]
    positions = shared_maps[4]

    # ----------------------------------------
    # 4. Maschera globale terra/mare
    # ----------------------------------------

    # 1 = mare, 0 = terra
    water_mask = env.navigation.water_mask.astype(
        np.float32
    )

    # ----------------------------------------
    # 5. Costruzione dei 6 canali
    # ----------------------------------------

    maps = np.stack(
        [
            concentration,
            u,
            v,
            exploration,
            positions,
            water_mask
        ],
        axis=0
    ).astype(np.float32)

    # I NaN del NetCDF non devono entrare
    # nella rete neurale.
    maps = np.nan_to_num(
        maps,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    numeric = np.array(
        [wind_u, wind_v],
        dtype=np.float32
    )

    if not np.all(np.isfinite(numeric)):
        raise ValueError("Vento non valido.")

    return CriticObservation(
        maps=maps,
        numeric=numeric
    )


class MarineCritic(nn.Module):
    """
    Critic centralizzato leggero per CPU.

    Input:
        maps:    (batch, 6, 251, 301)
        numeric: (batch, 2)

    Output:
        values:  (batch,)

    Il Critic restituisce un valore per
    ciascuno stato centralizzato della squadra.
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------------
        # 1. CNN per le sei mappe globali
        # ----------------------------------------

        self.cnn = nn.Sequential(
            nn.Conv2d(
                in_channels=6,
                out_channels=8,
                kernel_size=5,
                stride=2,
                padding=2
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        # 32 canali x 4 x 4 celle
        feature_dim = 32 * 4 * 4

        # ----------------------------------------
        # 2. MLP del Critic
        # ----------------------------------------

        # 512 feature CNN + 2 valori del vento
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim + 2, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            # Un valore per la squadra
            nn.Linear(64, 1)
        )

    def forward(self, maps, numeric):
        """
        CNN -> feature -> concatenazione
        con il vento -> MLP -> V(s).
        """

        if maps.ndim != 4 or maps.shape[1] != 6:
            raise ValueError(
                "maps deve avere shape (batch, 6, Y, X)."
            )

        if numeric.ndim != 2 or numeric.shape[1] != 2:
            raise ValueError(
                "numeric deve avere shape (batch, 2)."
            )

        if maps.shape[0] != numeric.shape[0]:
            raise ValueError(
                "Dimensioni dei batch non coincidenti."
            )

        # Caratteristiche delle mappe globali
        features = self.cnn(maps)

        # Aggiungiamo le due componenti del vento
        combined = torch.cat(
            [features, numeric],
            dim=1
        )

        # Stima del valore dello stato
        values = self.mlp(combined)

        # Da (batch, 1) a (batch,)
        return values.squeeze(-1)
