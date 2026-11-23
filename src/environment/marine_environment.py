
import numpy as np

from src.dataset.netcdf_loader import MarineNetCDFLoader
from src.robots.robot import MarineRobot
from src.robots.sensor import MarineSensor
from src.environment.navigation import NavigationMap
from src.visualization.episode_recorder import EpisodeRecorder
from src.environment.exploration_map import ExplorationMap
from src.environment.rewards import compute_team_reward

class MarineEnvironment:

    def __init__(
        self,
        scenario,
        num_robots=3,
        dt_seconds=10.0,
        speed_mps=1.0,
        sensor_radius_m=30.0,
        concentration_threshold=0.5,
        max_steps=180,
        seed=42,
        record_episode=False
    ):
        # Parametri della simulazione
        self.num_robots = num_robots
        self.dt = dt_seconds
        self.speed = speed_mps
        self.sensor_radius = sensor_radius_m
        self.threshold = concentration_threshold
        self.max_steps = max_steps


        # Generatore casuale
        self.rng = np.random.default_rng(seed)

        # Lettura dei dati e controllo della costa
        self.loader = MarineNetCDFLoader(scenario)
        self.exploration_map = ExplorationMap(
            x=self.loader.x,
            y=self.loader.y,
            decay_seconds=600.0
        )
        self.navigation = NavigationMap(self.loader)

        # Stato dell'episodio
        self.robots = []
        self.time_seconds = 0.0
        self.step_count = 0
        self.done = False

        # Inizializzazione del registratore di episodi se necessario
        self.recorder = (
            EpisodeRecorder()
            if record_episode
            else None
        )

    def reset(self, start_time_seconds=0.0):
        """
        Inizia un nuovo episodio.

        Crea i robot in posizioni marine casuali,
        con una distanza minima tra loro.
        """

        # Verifichiamo che ci siano abbastanza dati
        end_time = (
            start_time_seconds + self.max_steps * self.dt
        )

        if (
            start_time_seconds < 0
            or end_time > self.loader.max_time_seconds
        ):
            raise ValueError(
                "Intervallo temporale fuori dal NetCDF."
            )

        self.time_seconds = float(start_time_seconds)
        self.step_count = 0
        self.done = False
        self.robots = []

        # Celle marine disponibili
        water_cells = np.argwhere(
            self.navigation.water_mask
        )

        if len(water_cells) == 0:
            raise RuntimeError("Nessuna cella marina.")

        self.exploration_map.reset() # pulisce la mappa di esplorazione

        observations = []

        for robot_id in range(self.num_robots):

            # Cerchiamo una posizione iniziale valida
            for attempt in range(1000):

                index = self.rng.integers(
                    len(water_cells)
                )

                iy, ix = water_cells[index]

                x = float(self.loader.x[ix])
                y = float(self.loader.y[iy])

                # Evitiamo robot troppo vicini
                too_close = any(
                    np.hypot(x - robot.x, y - robot.y)
                    < 30.0
                    for robot in self.robots
                )

                if too_close:
                    continue

                sensor = MarineSensor(
                    radius_m=self.sensor_radius,
                    reliability_sigma_m=15.0,
                    noise_std_at_robot=0.0
                )

                robot = MarineRobot(
                    robot_id=robot_id,
                    x=x,
                    y=y,
                    sensor=sensor
                )

                obs = robot.sense(
                    self.loader,
                    self.time_seconds
                )

                # Deve esserci almeno una misura valida
                if not np.any(obs.valid_mask):
                    continue

                # Evitiamo successi immediati
                if np.any(
                    obs.concentration[obs.valid_mask]
                    > self.threshold
                ):
                    continue

                self.robots.append(robot)
                observations.append(obs)
                break

            else:
                raise RuntimeError(
                    "Impossibile posizionare i robot."
                )

        # Inseriamo nella mappa condivisa
        # le prime osservazioni dei tre robot
        self._update_exploration_map(observations)

        # Inizia a registrare le posizioni iniziali se il registratore è attivo
        if self.recorder is not None:
            self.recorder.start(
                self.time_seconds,
                self.robots
            )

        return observations

    def step(self, actions):
        """
        Esegue un passo di 10 secondi simulati.

        Le azioni vengono proposte liberamente.
        Se un movimento collide con la terra,
        il robot resta fermo e riceve una penalità.

        La squadra riceve inoltre un bonus quando
        osserva nuove celle valide della mappa.
        """

        if self.done:
            raise RuntimeError(
                "Episodio terminato: chiama reset()."
            )

        if len(actions) != self.num_robots:
            raise ValueError(
                "Serve un'azione per ogni robot."
            )

        collision_count = 0
        collision_flags = []

        # 1. Contiamo le celle osservate PRIMA del passo
        observed_before = np.count_nonzero(
            self.exploration_map.ever_observed
        )

        # 2. Calcoliamo i movimenti proposti
        for robot, action in zip(self.robots, actions):

            new_x, new_y = robot.compute_next_position(
                action=int(action),
                speed_mps=self.speed,
                dt_seconds=self.dt
            )

            # 3. Controlliamo la costa
            collision = self.navigation.path_collides(
                robot.x,
                robot.y,
                new_x,
                new_y
            )

            collision_flags.append(bool(collision))

            if collision:
                collision_count += 1

                # Movimento non applicato.
                # Nessuna action mask.
            else:
                robot.set_position(new_x, new_y)

        # 4. Avanziamo il tempo simulato
        self.time_seconds += self.dt
        self.step_count += 1

        # 5. Tutti i robot campionano C, U e V
        observations = [
            robot.sense(self.loader, self.time_seconds)
            for robot in self.robots
        ]

        # 6. Aggiorniamo la mappa condivisa
        self._update_exploration_map(observations)

        # 7. Contiamo le celle osservate DOPO il passo
        observed_after = np.count_nonzero(
            self.exploration_map.ever_observed
        )

        # Celle osservate per la prima volta
        new_cells = observed_after - observed_before

        # 8. Controlliamo la soglia di inquinamento
        success = any(
            np.any(
                obs.concentration[obs.valid_mask]
                > self.threshold
            )
            for obs in observations
        )

        # 9. Calcoliamo il reward condiviso
        reward = compute_team_reward(
            success=success,
            collision_count=collision_count,
            new_cells=new_cells
        )

        # 10. Condizioni di fine episodio
        terminated = bool(success)

        truncated = (
                self.step_count >= self.max_steps
                and not terminated
        )

        self.done = terminated or truncated

        # 11. Informazioni di debug
        info = {
            "time_seconds": self.time_seconds,
            "step_count": self.step_count,
            "collisions": collision_count,
            "success": success,
            "new_cells": int(new_cells),
            "observed_cells": int(observed_after)
        }

        # 12. Registrazione del passo
        if self.recorder is not None:
            self.recorder.record_step(
                time_seconds=self.time_seconds,
                robots=self.robots,
                actions=actions,
                reward=reward,
                collisions=collision_flags
            )

        return (
            observations,
            reward,
            terminated,
            truncated,
            info
        )

    def close(self):
        """Chiude i file NetCDF aperti."""
        self.loader.close()

    def _update_exploration_map(self, observations):
        """
        Aggiorna le mappe condivise utilizzando
        le osservazioni dei tre robot.

        Tutte le osservazioni sono effettuate
        allo stesso tempo simulato.
        """

        for observation in observations:
            self.exploration_map.update(
                observation=observation,
                time_seconds=self.time_seconds
            )

    def get_shared_maps(self):
        """
        Restituisce le 6 mappe condivise
        che saranno elaborate dalla ResNet.

        Shape: (6, 251, 301)
        """

        return self.exploration_map.get_maps(
            self.robots
        )