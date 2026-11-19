
from functools import lru_cache

import numpy as np
import xarray as xr


# Nome già verificato nel file delle concentrazioni
CONCENTRATION_VARIABLE = "Concentration - component 1"

U_VARIABLE = None
V_VARIABLE = None


def _time_to_seconds(time_values):
    """Converte i timestamp in secondi dal primo frame."""

    values = np.asarray(time_values)

    if len(values) == 0:
        raise ValueError("Asse temporale vuoto.")

    if np.issubdtype(values.dtype, np.datetime64):
        # trasformiamo in secondi dal primo timestamp
        seconds = (
            (values - values[0]) / np.timedelta64(1, "s")
        )
    elif np.issubdtype(values.dtype, np.number):
        # Per un asse numerico assumiamo valori in secondi.
        seconds = values.astype(np.float64) - float(values[0])
    else:
        raise TypeError(
            "Formato temporale non supportato: "
            f"{values.dtype}"
        )

    seconds = np.asarray(seconds, dtype=np.float64)

    # verificare se l'array seconds è strettamente crescente
    if not np.all(np.diff(seconds) > 0):
        raise ValueError("I timestamp non sono crescenti.")

    return seconds


def _find_variable(ds, requested, axis):
    """Identifica la variabile U o V del NetCDF."""

    if requested is not None:
        if requested not in ds.data_vars:
            raise KeyError(
                f"Variabile '{requested}' non trovata. "
                f"Disponibili: {list(ds.data_vars)}"
            )
        return requested

    import re

    matches = []

    for name in ds.data_vars:
        normalized = name.lower().strip() # normalizza togliendo spazi iniziali e finali e togliendo maiuscole

        patterns = [
            rf"^{axis}($|[\s_-])",
            rf"^{axis}\s+velocity",
            rf"velocity[\s_-]+{axis}($|[\s_-])",
        ]

        if any(re.search(p, normalized) for p in patterns):
            matches.append(name)

    if len(matches) != 1:
        raise ValueError(
            f"Impossibile identificare automaticamente "
            f"la corrente {axis.upper()}.\n"
            f"Variabili disponibili: {list(ds.data_vars)}\n"
            f"Imposta {axis.upper()}_VARIABLE nel loader."
        )

    return matches[0]


class MarineNetCDFLoader:
    """
    Lettura di concentrazione e correnti per uno scenario.

    - Tempo espresso in "secondi"
    - Interpolazione lineare temporale
    - Campionamento spaziale sulla cella più vicina
    - Cache dei frame
    """

    def __init__(self, scenario):

        self.scenario = scenario

        self.conc_ds = xr.open_dataset(
            scenario.concentration_file
        )

        try:
            self.current_ds = xr.open_dataset(
                scenario.currents_file
            )

            self.conc_name = CONCENTRATION_VARIABLE

            if self.conc_name not in self.conc_ds.data_vars:
                raise KeyError(
                    f"Concentrazione '{self.conc_name}' "
                    f"non trovata. Variabili disponibili: "
                    f"{list(self.conc_ds.data_vars)}"
                )

            self.u_name = _find_variable(
                self.current_ds, U_VARIABLE, "u"
            )

            self.v_name = _find_variable(
                self.current_ds, V_VARIABLE, "v"
            )

            # Coordinate spaziali
            self.x = np.asarray(
                self.conc_ds["x"].values, dtype=np.float64
            )
            self.y = np.asarray(
                self.conc_ds["y"].values, dtype=np.float64
            )

            self.times = _time_to_seconds(
                self.conc_ds["time"].values
            )

            # Prima versione: richiediamo una griglia e
            # un asse temporale condivisi tra i due file.
            if not np.array_equal(
                self.conc_ds["time"].values,
                self.current_ds["time"].values
            ):
                raise ValueError(
                    "Concentrazione e correnti hanno "
                    "timestamp diversi."
                )

            if not (
                np.allclose(self.x, self.current_ds["x"].values)
                and np.allclose(self.y, self.current_ds["y"].values)
            ):
                raise ValueError(
                    "Le griglie spaziali dei due file "
                    "non coincidono."
                )

            self.num_frames = len(self.times)
            self.max_time_seconds = float(self.times[-1])

        except Exception:
            self.current_ds.close()
            self.conc_ds.close()
            raise

    def _nearest_indices(self, x, y):
        """Trova la cella di griglia più vicina."""

        x = float(x)
        y = float(y)

        if (
            x < self.x.min() or x > self.x.max()
            or y < self.y.min() or y > self.y.max()
        ):
            raise ValueError(
                f"Posizione fuori griglia: ({x}, {y})"
            )

        ix = int(np.argmin(np.abs(self.x - x)))
        iy = int(np.argmin(np.abs(self.y - y)))

        return iy, ix

    def _time_indices(self, time_seconds):
        """Restituisce frame inferiore, superiore e peso."""

        t = float(time_seconds)

        if not np.isfinite(t):
            raise ValueError("Tempo non valido.")

        if t < 0 or t > self.max_time_seconds:
            raise ValueError(
                f"Tempo {t}s fuori intervallo "
                f"[0, {self.max_time_seconds}]"
            )

        lower = int(np.searchsorted(
            self.times, t, side="right"
        ) - 1)

        # se siamo sull'ultimo frame, non c'è frame successivo
        if lower == self.num_frames - 1:
            return lower, lower, 0.0

        upper = lower + 1

        t0 = self.times[lower]
        t1 = self.times[upper]

        alpha = (t - t0) / (t1 - t0)

        return lower, upper, float(alpha)

    @lru_cache(maxsize=256)
    def _load_frame(self, kind, frame_idx):
        """Carica un frame completo; i successivi riutilizzano la cache."""

        if kind == "concentration":
            ds = self.conc_ds
            variable_name = self.conc_name
        elif kind == "u":
            ds = self.current_ds
            variable_name = self.u_name
        elif kind == "v":
            ds = self.current_ds
            variable_name = self.v_name
        else:
            raise ValueError(f"Campo sconosciuto: {kind}")

        frame = (
            ds[variable_name]
            .isel(time=frame_idx) #seleziona un preciso istante del NetCDF
            .transpose("y", "x") #mette le dimensioni nell'ordine desiderato
            .values #ottiene l'array numerico
        )

        return np.asarray(frame, dtype=np.float32) #trasforma in float32 per risparmiare memoria

    # Campionamento e interpolazione
    def _sample(self, kind, x, y, time_seconds):
        """Campiona un campo in posizione e tempo."""

        iy, ix = self._nearest_indices(x, y)

        lower, upper, alpha = self._time_indices(
            time_seconds
        )

        frame0 = self._load_frame(kind, lower)
        value0 = float(frame0[iy, ix])

        # Se siamo esattamente sul frame, non serve
        # leggere quello successivo.
        if alpha == 0.0 or lower == upper:
            value = value0
        else:
            frame1 = self._load_frame(kind, upper)
            value1 = float(frame1[iy, ix])

            value = (
                (1.0 - alpha) * value0
                + alpha * value1
            )

        # Le celle non valide non devono essere interpretate
        # come concentrazione nulla.
        if not np.isfinite(value):
            raise ValueError(
                f"Cella non valida: ({x}, {y}), "
                f"campo={kind}, tempo={time_seconds}s"
            )

        return value

    def get_concentration(self, x, y, time_seconds):
        return self._sample(
            "concentration", x, y, time_seconds
        )

    def sample_cells(self, iy, ix, time_seconds):
        """
        Legge C, U e V in più celle contemporaneamente.

        iy, ix: array di indici della griglia
        time_seconds: tempo simulato in secondi

        Restituisce tre array NumPy:
            concentration, u, v
        """

        iy = np.asarray(iy, dtype=np.int64)
        ix = np.asarray(ix, dtype=np.int64)

        if iy.shape != ix.shape:
            raise ValueError(
                "iy e ix devono avere la stessa forma."
            )

        if (
                np.any(iy < 0)
                or np.any(iy >= len(self.y))
                or np.any(ix < 0)
                or np.any(ix >= len(self.x))
        ):
            raise IndexError("Indici fuori dalla griglia.")

        lower, upper, alpha = self._time_indices(
            time_seconds
        )

        def read_field(kind):

            frame0 = self._load_frame(kind, lower)
            values0 = frame0[iy, ix]

            if alpha == 0.0 or lower == upper:
                return np.asarray(
                    values0, dtype=np.float32
                ).copy()

            frame1 = self._load_frame(kind, upper)
            values1 = frame1[iy, ix]

            values = ( # interpolazione lineare tra i due frame
                    (1.0 - alpha) * values0
                    + alpha * values1
            )

            return np.asarray(
                values, dtype=np.float32
            )

        concentration = read_field("concentration")
        u = read_field("u")
        v = read_field("v")

        return concentration, u, v

    def get_current(self, x, y, time_seconds):
        u = self._sample("u", x, y, time_seconds)
        v = self._sample("v", x, y, time_seconds)
        return u, v

    def get_concentration_frame(self, frame_idx):
        """Restituisce una mappa completa per analisi/debug."""
        if not 0 <= frame_idx < self.num_frames:
            raise IndexError("Indice del frame non valido.")

        return self._load_frame(
            "concentration", frame_idx
        ).copy()

    def close(self):
        self._load_frame.cache_clear()
        self.current_ds.close()
        self.conc_ds.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

# # metodo per la visualizzazione grafica dell'intera mappa della concentrazione a un dato tempo simulato
#     def get_concentration_map(self, time_seconds):
#         """
#         Restituisce l'intera mappa della concentrazione
#         interpolata al tempo simulato richiesto.
#         """
#
#         lower, upper, alpha = self._time_indices(
#             time_seconds
#         )
#
#         # Primo frame
#         frame0 = self._load_frame(
#             "concentration", lower
#         )
#
#         # Se siamo esattamente su un frame
#         if alpha == 0.0 or lower == upper:
#             return frame0.copy()
#
#         # Frame successivo
#         frame1 = self._load_frame(
#             "concentration", upper
#         )
#
#         # Interpolazione temporale
#         return (
#                 (1.0 - alpha) * frame0
#                 + alpha * frame1
#         ).astype(np.float32)

    def get_map(self, kind, time_seconds):
        """Restituisce l'intera mappa (251, 301) interpolata al tempo richiesto."""
        lower, upper, alpha = self._time_indices(time_seconds)
        frame0 = self._load_frame(kind, lower)

        if alpha == 0.0 or lower == upper:
            return frame0.copy()

        frame1 = self._load_frame(kind, upper)
        return ((1.0 - alpha) * frame0 + alpha * frame1).astype(np.float32)

    def get_concentration_map(self, time_seconds):
        return self.get_map("concentration", time_seconds)
