
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.distributions import Categorical
from torchvision.models import resnet18

import numpy as np

#Rappresenta di dati
@dataclass
class ActorObservation:
    """
    Input necessari per un singolo Actor.

    maps:
        Le 6 mappe condivise, shape (6, 251, 301).

    numeric:
        Posizione del robot e vento, shape (4,).
    """

    maps: np.ndarray
    numeric: np.ndarray

# Questo metodo prepara i dati
def build_actor_observations(env, wind_u, wind_v):
    """
    Prepara gli input dei tre Actor.

    Le mappe sono comuni a tutta la squadra.
    La posizione numerica cambia per ogni robot.

    Il vento viene passato esplicitamente.
    """

    # 1. Recuperiamo le mappe condivise
    shared_maps = env.get_shared_maps()

    expected_shape = (
        6,
        len(env.loader.y),
        len(env.loader.x)
    )

    if shared_maps.shape != expected_shape:
        raise ValueError(
            f"Shape mappe errata: {shared_maps.shape}"
        )

    # 2. Coordinate del dominio
    x_min = float(env.loader.x[0])
    x_max = float(env.loader.x[-1])

    y_min = float(env.loader.y[0])
    y_max = float(env.loader.y[-1])

    # 3. Creiamo un'osservazione per ogni robot
    actor_observations = []

    for robot in env.robots:

        # Normalizziamo la posizione in [0, 1]
        x_norm = (robot.x - x_min) / (x_max - x_min)
        y_norm = (robot.y - y_min) / (y_max - y_min)

        # Dati numerici per l'MLP
        numeric = np.array(
            [
                x_norm,
                y_norm,
                wind_u,
                wind_v
            ],
            dtype=np.float32
        )

        observation = ActorObservation(
            maps=shared_maps,
            numeric=numeric
        )

        actor_observations.append(observation)

    return actor_observations


class MarineActor(nn.Module):
    """
    Actor di MarineMAPPO.

    Input:
        maps:    (batch, 6, 251, 301)
        numeric: (batch, 4)

    Output:
        logits:  (batch, 9)

    La stessa rete e gli stessi pesi sono
    utilizzati da tutti e tre i robot.
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------
        # 1. Estrattore spaziale: ResNet18
        # ----------------------------------

        self.resnet = resnet18(weights=None)

        # Le ResNet standard ricevono 3 canali RGB.
        # Noi abbiamo 6 mappe numeriche.
        self.resnet.conv1 = nn.Conv2d(
            in_channels=6,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # ResNet18, prima del classificatore,
        # produce un vettore di 512 caratteristiche.
        feature_dim = self.resnet.fc.in_features

        # Rimuoviamo il classificatore ImageNet.
        # La ResNet diventa un estrattore di feature.
        self.resnet.fc = nn.Identity()

        # ----------------------------------
        # 2. MLP decisionale
        # ----------------------------------

        # 512 feature spaziali + 4 dati numerici.
        mlp_input_dim = feature_dim + 4

        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            # Una uscita per ciascuna delle 9 azioni.
            nn.Linear(128, 9)
        )

    def forward(self, maps, numeric):
        """
        Calcola i logits delle 9 azioni.

        Non sceglie ancora un'azione:
        restituisce i valori prodotti dalla rete.
        """

        if maps.ndim != 4 or maps.shape[1] != 6:
            raise ValueError(
                "maps deve avere shape (batch, 6, Y, X)."
            )

        if numeric.ndim != 2 or numeric.shape[1] != 4:
            raise ValueError(
                "numeric deve avere shape (batch, 4)."
            )

        if maps.shape[0] != numeric.shape[0]:
            raise ValueError(
                "Le dimensioni dei batch non coincidono."
            )

        # 1. Elaboriamo le mappe.
        spatial_features = self.resnet(maps)

        # 2. Aggiungiamo posizione e vento.
        combined = torch.cat(
            [spatial_features, numeric],
            dim=1
        )

        # 3. L'MLP produce 9 logits.
        logits = self.mlp(combined)

        return logits

    def get_distribution(self, maps, numeric):
        """
        Costruisce la distribuzione categoriale
        delle 9 azioni, a partire dai logits.
        """

        logits = self.forward(maps, numeric)

        return Categorical(logits=logits)

    def act(self, maps, numeric, deterministic=False):
        """
        Sceglie un'azione per ogni elemento del batch.

        Durante l'addestramento:
            deterministic=False
            Campiona dalla distribuzione.

        Durante la valutazione:
            deterministic=True
            Sceglie l'azione più probabile.

        Restituisce:
            actions:   (batch,)
            log_probs: (batch,)
        """

        with torch.no_grad():

            distribution = self.get_distribution(
                maps, numeric
            )

            if deterministic:
                actions = distribution.probs.argmax(dim=-1)
            else:
                actions = distribution.sample()

            log_probs = distribution.log_prob(actions)

        return actions, log_probs

    def evaluate_actions(self, maps, numeric, actions):
        """
        Valuta azioni già eseguite.

        Sarà utilizzato durante l'aggiornamento PPO:
        serve per ottenere le nuove log-probabilità
        e l'entropia della politica.
        """

        distribution = self.get_distribution(
            maps, numeric
        )

        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()

        return log_probs, entropy

