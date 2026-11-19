
from dataclasses import dataclass

import numpy as np


@dataclass
class RolloutStep:
    """
    Dati conservati per un singolo passo
    temporale dell'intera squadra.
    """

    actor_maps: np.ndarray
    actor_numeric: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray

    critic_maps: np.ndarray
    critic_numeric: np.ndarray

    value: float
    next_value: float
    reward: float

    terminated: bool
    truncated: bool


class RolloutBuffer:
    """
    Memoria temporanea per MAPPO.

    Salva una sola copia delle mappe dell'Actor
    e del Critic per ciascun passo temporale.

    Gestisce un numero variabile di robot.
    """

    def __init__(
        self,
        capacity=32, # si può conservare al massimo 32 transizioni della squadra
        gamma=0.99, # fattore di sconto
        gae_lambda=0.95, # Generalized Advantage Estimation
        seed=42 # serve per mescolare i minibatch durante l'addestramento
    ):
        if capacity <= 0:
            raise ValueError("capacity deve essere positiva.")

        if not (0.0 <= gamma <= 1.0):
            raise ValueError("gamma deve essere tra 0 e 1.")

        if not (0.0 <= gae_lambda <= 1.0):
            raise ValueError("gae_lambda deve essere tra 0 e 1.")

        self.capacity = int(capacity)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)

        self.rng = np.random.default_rng(seed)

        self.reset()

    def reset(self):
        """Svuota il buffer dopo un aggiornamento MAPPO."""

        self.steps = []
        self.advantages = None
        self.returns = None

    def __len__(self):
        return len(self.steps)

    def add(
        self,
        actor_maps,
        actor_numeric,
        actions,
        log_probs,
        critic_maps,
        critic_numeric,
        value,
        next_value,
        reward,
        terminated,
        truncated
    ):
        """
        Memorizza una transizione dell'intera squadra.

        I dati vengono copiati: cambiamenti
        successivi alle mappe dell'ambiente
        non modificano le osservazioni salvate.
        """

        if len(self.steps) >= self.capacity:
            raise RuntimeError(
                "Rollout buffer pieno. "
                "Eseguire l'aggiornamento MAPPO e reset()."
            )

        # Copiamo i dati per conservare una fotografia
        # esatta delle osservazioni al momento dell'azione.
        actor_maps = np.array(
            actor_maps, dtype=np.float32, copy=True
        )

        actor_numeric = np.array(
            actor_numeric, dtype=np.float32, copy=True
        )

        actions = np.array(
            actions, dtype=np.int64, copy=True
        )

        log_probs = np.array(
            log_probs, dtype=np.float32, copy=True
        )

        critic_maps = np.array(
            critic_maps, dtype=np.float32, copy=True
        )

        critic_numeric = np.array(
            critic_numeric, dtype=np.float32, copy=True
        )

        # Controlliamo le dimensioni.
        if actor_maps.ndim != 3 or actor_maps.shape[0] != 6:
            raise ValueError(
                "actor_maps deve avere shape (6, Y, X)."
            )

        if critic_maps.shape != actor_maps.shape:
            raise ValueError(
                "critic_maps deve avere la stessa shape "
                "di actor_maps."
            )

        if actor_numeric.ndim != 2 or actor_numeric.shape[1] != 4:
            raise ValueError(
                "actor_numeric deve avere shape (N, 4)."
            )

        num_robots = actor_numeric.shape[0]

        if num_robots == 0:
            raise ValueError("Serve almeno un robot.")

        if actions.shape != (num_robots,):
            raise ValueError("Shape delle azioni non valida.")

        if log_probs.shape != (num_robots,):
            raise ValueError("Shape delle log-probabilità non valida.")

        if critic_numeric.shape != (2,):
            raise ValueError(
                "critic_numeric deve avere shape (2,)."
            )

        if np.any((actions < 0) | (actions >= 9)):
            raise ValueError("Le azioni devono essere tra 0 e 8.")

        if not all(
            np.all(np.isfinite(array))
            for array in (
                actor_maps,
                actor_numeric,
                log_probs,
                critic_maps,
                critic_numeric
            )
        ):
            raise ValueError("Gli input contengono NaN o infiniti.")

        if terminated and truncated:
            raise ValueError(
                "Un passo non può essere terminated "
                "e truncated contemporaneamente."
            )

        scalars = [value, next_value, reward]

        if not np.all(np.isfinite(scalars)):
            raise ValueError("Valore o reward non valido.")

        # Le mappe hanno dimensioni fisse, mentre
        # il numero di robot può cambiare tra episodi.
        if self.steps:
            if actor_maps.shape != self.steps[0].actor_maps.shape:
                raise ValueError("La griglia è cambiata nel rollout.")

        step = RolloutStep(
            actor_maps=actor_maps,
            actor_numeric=actor_numeric,
            actions=actions,
            log_probs=log_probs,
            critic_maps=critic_maps,
            critic_numeric=critic_numeric,
            value=float(value),
            next_value=float(next_value),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated)
        )

        self.steps.append(step)

        # I vantaggi devono essere ricalcolati
        # quando aggiungiamo nuove esperienze.
        self.advantages = None
        self.returns = None

    def compute_gae(self):
        """
        Calcola Generalized Advantage Estimation.

        Restituisce due vettori:
            advantages: (T,)
            returns:    (T,)

        Un vantaggio e un return per ciascun
        passo della squadra, coerentemente
        con reward e Critic condivisi.
        """

        if not self.steps:
            raise RuntimeError("Il buffer è vuoto.")

        n = len(self.steps)

        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        next_advantage = 0.0

        # Procediamo dal passo più recente al più vecchio.
        for t in reversed(range(n)):

            step = self.steps[t]

            # Se il rilevamento ha terminato l'episodio,
            # non esistono ricompense future da stimare.
            bootstrap_mask = 0.0 if step.terminated else 1.0

            # Non propaghiamo il vantaggio attraverso
            # il confine tra due episodi diversi.
            continuation_mask = (
                0.0
                if step.terminated or step.truncated
                else 1.0
            )

            delta = (
                step.reward
                + self.gamma
                * step.next_value
                * bootstrap_mask
                - step.value
            )

            advantage = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation_mask
                * next_advantage
            )

            advantages[t] = advantage
            returns[t] = advantage + step.value

            next_advantage = advantage

        self.advantages = advantages
        self.returns = returns

        return advantages, returns

    def _check_ready(self):
        if self.advantages is None or self.returns is None:
            raise RuntimeError(
                "Eseguire compute_gae() prima di "
                "richiedere i minibatch."
            )

    def actor_minibatches(self, batch_size=8):
        """
        Genera minibatch per aggiornare l'Actor.

        Ogni esempio corrisponde a un robot
        in un determinato passo temporale.

        Le mappe vengono duplicate soltanto
        nel minibatch, non nella memoria.
        """

        self._check_ready()

        if batch_size <= 0:
            raise ValueError("batch_size deve essere positivo.")

        # Costruiamo gli indici (tempo, robot).
        indices = [
            (t, robot_id)
            for t, step in enumerate(self.steps)
            for robot_id in range(len(step.actions))
        ]

        self.rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):

            selected = indices[start:start + batch_size]

            maps = np.stack([
                self.steps[t].actor_maps
                for t, robot_id in selected
            ])

            numeric = np.stack([
                self.steps[t].actor_numeric[robot_id]
                for t, robot_id in selected
            ])

            actions = np.array([
                self.steps[t].actions[robot_id]
                for t, robot_id in selected
            ], dtype=np.int64)

            old_log_probs = np.array([
                self.steps[t].log_probs[robot_id]
                for t, robot_id in selected
            ], dtype=np.float32)

            advantages = np.array([
                self.advantages[t]
                for t, robot_id in selected
            ], dtype=np.float32)

            yield {
                "maps": maps,
                "numeric": numeric,
                "actions": actions,
                "old_log_probs": old_log_probs,
                "advantages": advantages
            }

    def critic_minibatches(self, batch_size=8):
        """
        Genera minibatch per aggiornare il Critic.

        Ogni esempio corrisponde a uno stato
        dell'intera squadra, non a un robot.
        """

        self._check_ready()

        if batch_size <= 0:
            raise ValueError("batch_size deve essere positivo.")

        indices = self.rng.permutation(len(self.steps))

        for start in range(0, len(indices), batch_size):

            selected = indices[start:start + batch_size]

            maps = np.stack([
                self.steps[t].critic_maps
                for t in selected
            ])

            numeric = np.stack([
                self.steps[t].critic_numeric
                for t in selected
            ])

            returns = self.returns[selected]

            yield {
                "maps": maps,
                "numeric": numeric,
                "returns": returns
            }
