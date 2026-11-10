from dataclasses import dataclass
import numpy as np

@dataclass
class SensorData:
    """
    Classe che rappresenta i dati raccolti da un sensore marino.
    """
    concentration: np.ndarray  # Dati di concentrazione
    u: np.ndarray  # Componente della corrente in direzione x
    v: np.ndarray  # Componente della corrente in direzione y
    reliability: np.ndarray
    valid_mask: np.ndarray  # Maschera booleana per indicare dati validi
    x_grid: np.ndarray  # Coordinate x della griglia
    y_grid: np.ndarray  # Coordinate y della griglia

    # info dei sensori sull' ambiente circostante
    observed_mask: np.ndarray
    obstacle_mask: np.ndarray


class MarineSensor:
    def __init__(self, radius_m=30.0,
                 reliability_sigma_m = 15.0,
                 noise_std_at_robot = 0.00,
                 seed=None):
        """
        Inizializza il sensore marino con i parametri specificati.

        :param radius_m: Raggio del sensore in metri.
        :param reliability_sigma_m: Deviazione standard per la funzione di affidabilità.
        :param noise_std_at_robot: Deviazione standard del rumore a distanza zero.
        :param seed: Seed per il generatore di numeri casuali.
        """

        # impostiamo i parametri del sensore a float per evitare problemi di tipo
        self.radius_m = float(radius_m)
        self.sigma_m = float(reliability_sigma_m)
        self.noise_std = float(noise_std_at_robot)

        self.rng = np.random.default_rng(seed)

    def observe(self, loader, robot_x, robot_y, time_seconds):
        """
        Osserva i dati del sensore in base alla posizione e al tempo del robot.

        :param loader: Oggetto che carica i dati del sensore.
        :param robot_x: Coordinata x del robot.
        :param robot_y: Coordinata y del robot.
        :param time_seconds: Tempo corrente del robot.
        :return: Oggetto SensorData contenente i dati osservati.
        """
        robot_x = float(robot_x)
        robot_y = float(robot_y)

        # sicuramente è 10 ma cosi togliamo eventuali anomalie nei dati del loader
        dx = float(np.median(np.diff(loader.x)))
        dy = float(np.median(np.diff(loader.y)))

        # Troviamo la cella più vicina al robot (numero cella)
        center_ix = int(
            np.argmin(np.abs(loader.x - robot_x))
        )

        center_iy = int(
            np.argmin(np.abs(loader.y - robot_y))
        )

        # Calcoliamo quante celle coprire (30/10 = 3 celle in ogni direzione)
        nx = int(np.ceil(self.radius_m / dx)) #ceil serve per arrotondare all'intero superiore, così da includere tutte le celle che potrebbero essere parzialmente coperte dal raggio del sensore
        ny = int(np.ceil(self.radius_m / dy))

        # Indici relativi alla cella centrale
        offsets_x = np.arange(-nx, nx + 1)
        offsets_y = np.arange(-ny, ny + 1)

        # Indici delle celle del NetCDF (numero cella)
        ix = center_ix + offsets_x
        iy = center_iy + offsets_y

        #Crea due matrici che contengono gli indici di tutte le celle della finestra permettono di avere una coppia di indici frame[IY, IX]
        IX, IY = np.meshgrid(ix, iy)

        # Verifichiamo quali celle sono nella griglia
        inside_grid = (
                (IX >= 0)
                & (IX < len(loader.x))
                & (IY >= 0)
                & (IY < len(loader.y))
        )

        # Coordinate spaziali della finestra (coordinate reali)
        X = (
                loader.x[center_ix]
                + offsets_x[None, :] * dx
        )

        Y = (
                loader.y[center_iy]
                + offsets_y[:, None] * dy
        )

        X, Y = np.broadcast_arrays(X, Y)

        # Calcoliamo le distanze reali dal robot
        distances = np.sqrt(
            (X - robot_x) ** 2
            + (Y - robot_y) ** 2
        )

        circle_mask = distances <= self.radius_m

        # Leggiamo solo le celle nel cerchio
        candidate_mask = inside_grid & circle_mask

        shape = IX.shape # sarà (7, 7) se il raggio è 30 e la griglia è 10

        concentration = np.full(
            shape, np.nan, dtype=np.float32
        )

        u = np.full(
            shape, np.nan, dtype=np.float32
        )

        v = np.full(
            shape, np.nan, dtype=np.float32
        )

        # applichiamo maschera booleana per selezionare celle utili
        cell_iy = IY[candidate_mask]
        cell_ix = IX[candidate_mask]

        if len(cell_iy) > 0:
            c_values, u_values, v_values = (
                loader.sample_cells( # passiamo soltanto quelle all'interno del cerchio
                    cell_iy,
                    cell_ix,
                    time_seconds
                )
            )

            concentration[candidate_mask] = c_values
            u[candidate_mask] = u_values
            v[candidate_mask] = v_values

        # Escludiamo celle prive di dati validi (False o Nan)
        valid_mask = (
                candidate_mask
                & np.isfinite(concentration)
                & np.isfinite(u)
                & np.isfinite(v)
        )

        # Attendibilità gaussiana
        reliability = np.exp(
            -(distances ** 2)
            / (2.0 * self.sigma_m ** 2)
        ).astype(np.float32)

        reliability[~valid_mask] = 0.0

        # Rumore opzionale sulle concentrazioni
        if self.noise_std > 0 and np.any(valid_mask):
            weights = np.maximum(
                reliability[valid_mask], 0.05
            )

            local_std = self.noise_std / weights

            noise = self.rng.normal(
                loc=0.0,
                scale=local_std
            )

            concentration[valid_mask] = np.maximum(
                0.0,
                concentration[valid_mask] + noise
            )
        #ha true le celle che sono state osservate dal sensore (anche se non valide)
        observed_mask = candidate_mask.copy() # TODO: controlla se copy potrebbe essere costoso...
        # ha true le celle che hanno un ostacolo
        obstacle_mask = (
                observed_mask
                & ~np.isfinite(concentration)
        )

        return SensorData(
            concentration=concentration,
            u=u,
            v=v,
            reliability=reliability,
            valid_mask=valid_mask,
            x_grid=X,
            y_grid=Y,
            observed_mask = observed_mask,
            obstacle_mask = obstacle_mask
        )

