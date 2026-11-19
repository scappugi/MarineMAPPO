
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

class SmallCNN(nn.Module):
    """
    Estrattore spaziale leggero per CPU.

    Input:
        (batch, 6, 251, 301)

    Output:
        (batch, 512)
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # 6 -> 8 canali
            nn.Conv2d(
                in_channels=6,
                out_channels=8,
                kernel_size=5,
                stride=2,
                padding=2
            ),
            nn.ReLU(),

            # 8 -> 16 canali
            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            # 16 -> 32 canali
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            # Produciamo una griglia finale 4 x 4
            nn.AdaptiveAvgPool2d((4, 4)),

            # Da (32, 4, 4) a 512 valori
            nn.Flatten()
        )

        self.output_dim = 32 * 4 * 4

    def forward(self, maps):
        return self.features(maps)


class MarineActor(nn.Module):
    """
    Actor condiviso di MarineMAPPO.

    backbone:
        "small_cnn" -> versione leggera per CPU
        "resnet18"  -> versione con ResNet18

    Input:
        maps:    (batch, 6, 251, 301)
        numeric: (batch, 4)

    Output:
        logits:  (batch, 9)
    """

    def __init__(self, backbone="small_cnn"):
        super().__init__()

        self.backbone = backbone

        # ---------------------------------
        # 1. Estrattore spaziale
        # ---------------------------------

        if backbone == "small_cnn":

            self.small_cnn = SmallCNN()
            feature_dim = self.small_cnn.output_dim

        elif backbone == "resnet18":

            self.resnet = resnet18(weights=None)

            # ResNet standard: 3 canali RGB.
            # MarineMAPPO: 6 mappe numeriche.
            self.resnet.conv1 = nn.Conv2d(
                in_channels=6,
                out_channels=64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            )

            feature_dim = self.resnet.fc.in_features

            # Eliminiamo il classificatore ImageNet.
            self.resnet.fc = nn.Identity()

        else:
            raise ValueError(
                f"Backbone non supportato: {backbone}"
            )

        # ---------------------------------
        # 2. MLP finale
        # ---------------------------------

        self.mlp = nn.Sequential(
            nn.Linear(feature_dim + 4, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 9)
        )

    def forward(self, maps, numeric):
        """
        ResNet/CNN -> feature -> MLP -> logits.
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

        # Estrazione delle feature spaziali
        if self.backbone == "small_cnn":
            features = self.small_cnn(maps)
        else:
            features = self.resnet(maps)

        # Concatenazione delle feature con
        # posizione del robot e vento
        combined = torch.cat(
            (features, numeric),
            dim=1
        )

        # Nove logits delle azioni
        return self.mlp(combined)

    def get_distribution(self, maps, numeric):
        """
        Distribuzione delle nove azioni.
        """

        logits = self.forward(maps, numeric)

        return Categorical(logits=logits)

    def act(self, maps, numeric, deterministic=False):
        """
        Sceglie le azioni e restituisce
        le relative log-probabilità.
        """

        with torch.no_grad():

            distribution = self.get_distribution(
                maps, numeric
            )

            if deterministic:
                actions = distribution.probs.argmax(
                    dim=-1
                )
            else:
                actions = distribution.sample()

            log_probs = distribution.log_prob(
                actions
            )

        return actions, log_probs

    def evaluate_actions(self, maps, numeric, actions):
        """
        Utilizzato durante l'aggiornamento PPO.

        Qui NON usiamo torch.no_grad(),
        perché servono i gradienti.
        """

        distribution = self.get_distribution(
            maps, numeric
        )

        log_probs = distribution.log_prob(
            actions
        )

        entropy = distribution.entropy()

        return log_probs, entropy


