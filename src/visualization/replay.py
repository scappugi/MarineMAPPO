
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle

from src.dataset.catalog import MarineCatalog
from src.dataset.netcdf_loader import MarineNetCDFLoader


def create_replay_video(
    episode_path,
    video_path,
    fps=15,
    frame_stride=1
):
    """
    Genera un video MP4 di un episodio già registrato.

    fps: fotogrammi al secondo del video.
    frame_stride: ogni quanti passi mostrare un frame.

    Il video NON riesegue la simulazione.
    """

    if fps <= 0 or frame_stride < 1:
        raise ValueError("FPS o frame_stride non validi.")

    if not FFMpegWriter.isAvailable():
        raise RuntimeError(
            "FFmpeg non disponibile. "
            "Installalo per generare video MP4."
        )

    # ==========================================
    # 1. LEGGIAMO L'EPISODIO REGISTRATO
    # ==========================================

    with np.load(episode_path, allow_pickle=False) as data:
        times = data["times"]
        positions = data["positions"]
        collisions = data["collisions"]

        source_id = int(data["source_id"].item())
        wind_id = str(data["wind_id"].item())

    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("Formato delle posizioni non valido.")

    if len(times) != len(positions):
        raise ValueError("Tempi e posizioni non corrispondono.")

    num_robots = positions.shape[1]

    # Quali passi rappresentare nel video?
    frame_indices = list(
        range(0, len(times), frame_stride)
    )

    # Includiamo sempre l'ultimo istante.
    if frame_indices[-1] != len(times) - 1:
        frame_indices.append(len(times) - 1)

    video_path = Path(video_path)
    video_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==========================================
    # 2. APRIAMO IL NETCDF CORRISPONDENTE
    # ==========================================

    catalog = MarineCatalog()
    scenario = catalog.get_scenario(source_id, wind_id)

    with MarineNetCDFLoader(scenario) as loader:

        # Scala globale come nel tuo script originale
        concentration_data = loader.conc_ds[loader.conc_name]

        vmin = float(
            concentration_data.min(skipna=True)
        )
        vmax = float(
            concentration_data.max(skipna=True)
        )

        if vmax <= vmin:
            vmax = vmin + 1.0

        # ======================================
        # 3. CREIAMO LA MAPPA
        # ======================================

        fig, ax = plt.subplots(figsize=(11, 8))

        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("lightgray")

        first_map = loader.get_concentration_map(
            float(times[0])
        )

        mesh = ax.pcolormesh(
            loader.x,
            loader.y,
            np.ma.masked_invalid(first_map),
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax
        )

        fig.colorbar(
            mesh,
            ax=ax,
            label="Concentrazione"
        )

        ax.set_xlabel("X (metri)")
        ax.set_ylabel("Y (metri)")
        ax.set_aspect("equal")

        # ======================================
        # 4. CREIAMO I ROBOT
        # ======================================

        colors = ["red", "cyan", "orange"]

        robot_points = []
        sensor_circles = []
        trajectories = []

        for i in range(num_robots):

            x = positions[0, i, 0]
            y = positions[0, i, 1]

            color = colors[i % len(colors)]

            point, = ax.plot(
                [x], [y],
                "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                label=f"Robot {i + 1}"
            )

            circle = Circle(
                (x, y),
                radius=30.0,
                fill=False,
                edgecolor=color,
                linestyle="--"
            )

            ax.add_patch(circle)

            trail, = ax.plot(
                [x], [y],
                color=color,
                linewidth=1.5
            )

            robot_points.append(point)
            sensor_circles.append(circle)
            trajectories.append(trail)

        ax.legend(loc="upper right")
        fig.tight_layout()

        # ======================================
        # 5. GENERIAMO IL VIDEO
        # ======================================

        writer = FFMpegWriter(
            fps=fps,
            bitrate=3000,
            metadata={"title": "MarineMAPPO"}
        )

        try:
            with writer.saving(
                fig,
                str(video_path),
                dpi=110
            ):

                for frame_number, step in enumerate(
                    frame_indices
                ):

                    # Tempo ESATTO registrato
                    t = float(times[step])

                    # Ricostruiamo la concentrazione
                    new_map = loader.get_concentration_map(t)

                    # Sostituiamo completamente
                    # la mappa precedente
                    mesh.set_array(
                        np.ma.masked_invalid(
                            new_map
                        ).ravel()
                    )

                    # Aggiorniamo i tre robot
                    for i in range(num_robots):

                        x = positions[step, i, 0]
                        y = positions[step, i, 1]

                        robot_points[i].set_data(
                            [x], [y]
                        )

                        sensor_circles[i].center = (
                            x, y
                        )

                        # Mostriamo tutto il percorso
                        # fino al passo corrente
                        trajectories[i].set_data(
                            positions[:step + 1, i, 0],
                            positions[:step + 1, i, 1]
                        )

                        # con questa variante visualizziamo solo gli ultimi 500 passi del robot 
                        # start = max(0, step - 500)
                        #
                        # trajectories[i].set_data(
                        #     positions[start:step + 1, i, 0],
                        #     positions[start:step + 1, i, 1]
                        # )

                    # Collisioni accumulate
                    num_collisions = int(
                        np.sum(collisions[:step])
                    )

                    ax.set_title(
                        f"MarineMAPPO | SRC{source_id:03d} "
                        f"| {wind_id}\n"
                        f"Tempo simulato: {t:.0f} s "
                        f"| Passo: {step} "
                        f"| Collisioni: {num_collisions}"
                    )

                    # Scriviamo un fotogramma MP4
                    writer.grab_frame()

                    if frame_number % 30 == 0:
                        print(
                            f"Video: {frame_number + 1}"
                            f"/{len(frame_indices)} frame"
                        )

        finally:
            plt.close(fig)

    print(f"\nVideo creato: {video_path}")
