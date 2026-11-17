
import numpy as np


class ExplorationMap:
    """
    Memoria condivisa dai robot.

    Costruisce le 6 mappe che saranno
    fornite alla ResNet dell'Actor.
    """

    def __init__(self, x, y, decay_seconds=600.0):

        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)

        if self.x.ndim != 1 or self.y.ndim != 1:
            raise ValueError("X e Y devono essere vettori 1D.")

        if len(self.x) < 2 or len(self.y) < 2:
            raise ValueError("Griglia troppo piccola.")

        if not np.all(np.diff(self.x) > 0):
            raise ValueError("X deve essere crescente.")

        if not np.all(np.diff(self.y) > 0):
            raise ValueError("Y deve essere crescente.")

        if decay_seconds <= 0:
            raise ValueError("decay_seconds deve essere positivo.")

        self.dx = float(np.median(np.diff(self.x))) # sarà 10.0 se la griglia è 10 metri
        self.dy = float(np.median(np.diff(self.y)))

        if (
            not np.allclose(np.diff(self.x), self.dx)
            or not np.allclose(np.diff(self.y), self.dy)
        ):
            raise ValueError("La griglia deve essere regolare.")

        self.decay_seconds = float(decay_seconds)

        # ordine Y, X
        self.shape = (len(self.y), len(self.x))

        self.reset()

    def reset(self):
        """Cancella la memoria all'inizio di un episodio."""

        self.concentration = np.zeros(
            self.shape, dtype=np.float32
        )

        self.u = np.zeros(
            self.shape, dtype=np.float32
        )

        self.v = np.zeros(
            self.shape, dtype=np.float32
        )

        self.heatmap = np.zeros(
            self.shape, dtype=np.float32
        )

        self.obstacles = np.zeros(
            self.shape, dtype=np.float32
        )

        # Informazioni interne alla memoria. Non sono canali aggiuntivi per la ResNet.
        self.ever_observed = np.zeros(
            self.shape, dtype=bool
        )

        self.last_seen = np.full(
            self.shape, -np.inf, dtype=np.float64
        )

        self.measure_quality = np.zeros(
            self.shape, dtype=np.float32
        )

        self.map_time = None

    def _cell_indices(self, x_values, y_values):
        """
        Converte coordinate fisiche nelle
        corrispondenti celle della griglia (es: ix: 60030 -> ix: 3).
        """

        ix = np.rint(
            (np.asarray(x_values) - self.x[0]) / self.dx
        ).astype(int)

        iy = np.rint(
            (np.asarray(y_values) - self.y[0]) / self.dy
        ).astype(int)

        if (
            np.any(ix < 0)
            or np.any(ix >= len(self.x))
            or np.any(iy < 0)
            or np.any(iy >= len(self.y))
        ):
            raise ValueError("Coordinate fuori dalla griglia.")

        return iy, ix

    def advance_time(self, time_seconds):
        """
        Fa decadere la heatmap secondo
        il tempo simulato trascorso.
        """

        t = float(time_seconds)

        if not np.isfinite(t):
            raise ValueError("Tempo non valido.")

        if self.map_time is None:
            self.map_time = t
            return

        delta_t = t - self.map_time

        if delta_t < 0:
            raise ValueError("Il tempo non può tornare indietro.")

        if delta_t > 0:
            decay = np.exp(
                -delta_t / self.decay_seconds
            )

            self.heatmap *= np.float32(decay)
            self.map_time = t

    def update(self, observation, time_seconds):
        """
        Integra nella memoria una misura del sensore.

        Restituisce quante celle marine vengono
        osservate per la prima volta.
        """

        t = float(time_seconds)

        self.advance_time(t)

        # -------------------------------------
        # 1. Ostacoli osservati
        # -------------------------------------

        obstacle_mask = (
            observation.observed_mask
            & observation.obstacle_mask
        )

        if np.any(obstacle_mask): #se c'è almeno un ostacolo

            iy, ix = self._cell_indices(
                observation.x_grid[obstacle_mask],
                observation.y_grid[obstacle_mask]
            )

            self.obstacles[iy, ix] = 1.0

        # -------------------------------------
        # 2. Celle marine misurate
        # -------------------------------------

        valid = observation.valid_mask

        if not np.any(valid):
            return 0

        iy, ix = self._cell_indices(
            observation.x_grid[valid],
            observation.y_grid[valid]
        )

        # Contiamo soltanto celle mai osservate
        # All' inizio dell'episodio, ever_observed è tutto False!
        new_cells = np.count_nonzero(
            ~self.ever_observed[iy, ix]
        )

        self.ever_observed[iy, ix] = True

        # Affidabilità gaussiana del sensore
        weights = observation.reliability[valid]

        # -------------------------------------
        # 3. Aggiornamento della heatmap
        # -------------------------------------

        # La cella conserva il valore maggiore
        # tra il ricordo precedente (già decaduto)
        # e l'affidabilità della nuova misura.

        ### PER ORA LO TOLGO (Si tiene solo le ultime celle misurate)

        # np.maximum.at(
        #     self.heatmap,
        #     (iy, ix),
        #     weights
        # )

        # -------------------------------------
        # 4. Ultime misure C, U, V
        # -------------------------------------

        # Se due robot misurano la stessa cella
        # nello stesso istante, conserviamo la
        # misura con affidabilità maggiore.
        replace = (
            (t > self.last_seen[iy, ix])
            |
            (
                (t == self.last_seen[iy, ix])
                & (weights > self.measure_quality[iy, ix])
            )
        )

        iy_new = iy[replace]
        ix_new = ix[replace]

        self.heatmap[iy_new, ix_new] = weights[replace]

        self.concentration[iy_new, ix_new] = (
            observation.concentration[valid][replace]
        )

        self.u[iy_new, ix_new] = (
            observation.u[valid][replace]
        )

        self.v[iy_new, ix_new] = (
            observation.v[valid][replace]
        )

        self.measure_quality[iy_new, ix_new] = (
            weights[replace]
        )

        self.last_seen[iy_new, ix_new] = t

        return int(new_cells)

    def get_maps(self, robots):
        """
        Restituisce esattamente 6 mappe:

        0 - Concentrazione
        1 - Corrente U
        2 - Corrente V
        3 - Heatmap esplorazione
        4 - Posizioni attuali robot
        5 - Ostacoli conosciuti

        Shape: (6, Y, X)
        """

        robot_positions = np.zeros(
            self.shape, dtype=np.float32
        )

        for robot in robots:

            iy, ix = self._cell_indices(
                robot.x, robot.y
            )

            robot_positions[iy, ix] = 1.0

        maps = np.stack(
            [
                self.concentration,
                self.u,
                self.v,
                self.heatmap,
                robot_positions,
                self.obstacles
            ],
            axis=0
        )

        return maps.astype(np.float32, copy=False)
