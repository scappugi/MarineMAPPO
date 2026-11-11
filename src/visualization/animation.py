
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


def show_simulation(env, interval_ms=100):

    loader = env.loader

    # =========================================
    # 1. SCALA DEI COLORI ORIGINALE
    # =========================================

    print("Calcolo della scala globale...")

    data = loader.conc_ds[loader.conc_name]

    vmin = float(data.min(skipna=True))
    vmax = float(data.max(skipna=True))

    print(f"Concentrazione minima: {vmin}")
    print(f"Concentrazione massima: {vmax}")

    # =========================================
    # 2. PRECARICAMENTO DEI FRAME
    # =========================================

    start_time = env.time_seconds

    end_time = min(
        start_time
        + (env.max_steps - env.step_count) * env.dt,
        loader.max_time_seconds
    )

    # Primo frame necessario
    first_frame = int(
        np.searchsorted(
            loader.times,
            start_time,
            side="right"
        ) - 1
    )

    # Ultimo frame necessario
    last_frame = int(
        np.searchsorted(
            loader.times,
            end_time,
            side="left"
        )
    )

    last_frame = min(
        last_frame,
        loader.num_frames - 1
    )

    number_of_frames = last_frame - first_frame + 1

    # Precarichiamo soltanto episodi che
    # rientrano nella capacità della cache.
    if number_of_frames <= 80:

        print(
            f"Caricamento di {number_of_frames} "
            "frame di C, U e V..."
        )

        for i in range(first_frame, last_frame + 1):

            loader._load_frame("concentration", i)
            loader._load_frame("u", i)
            loader._load_frame("v", i)

        print("Caricamento completato!")

    else:
        print(
            "Episodio lungo: i frame saranno "
            "caricati progressivamente."
        )

    # =========================================
    # 3. CREAZIONE DEL GRAFICO
    # =========================================

    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    initial_map = loader.get_concentration_map(
        env.time_seconds
    )

    # Come xarray.plot(), utilizziamo
    # le coordinate reali X e Y.
    mesh = ax.pcolormesh(
        loader.x,
        loader.y,
        np.ma.masked_invalid(initial_map),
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

    # =========================================
    # 4. CREAZIONE DEI ROBOT
    # =========================================

    colors = ["red", "cyan", "orange"]

    points = []
    circles = []
    trails = []

    history_x = []
    history_y = []

    for i, robot in enumerate(env.robots):

        color = colors[i % len(colors)]

        point, = ax.plot(
            robot.x,
            robot.y,
            "o",
            color=color,
            markeredgecolor="white",
            markersize=8,
            label=f"Robot {i + 1}"
        )

        circle = Circle(
            (robot.x, robot.y),
            radius=env.sensor_radius,
            fill=False,
            edgecolor=color,
            linestyle="--"
        )

        ax.add_patch(circle)

        trail, = ax.plot(
            [robot.x],
            [robot.y],
            color=color,
            linewidth=1.5
        )

        points.append(point)
        circles.append(circle)
        trails.append(trail)

        history_x.append([robot.x])
        history_y.append([robot.y])

    ax.set_xlabel("X (metri)")
    ax.set_ylabel("Y (metri)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")

    rng = np.random.default_rng(123)

    # =========================================
    # 5. AGGIORNAMENTO DELL'ANIMAZIONE
    # =========================================

    def update(_):

        # Un movimento di 10 secondi simulati
        actions = rng.integers(
            0,
            9,
            size=env.num_robots
        ).tolist()

        observations, reward, terminated, truncated, info = (
            env.step(actions)
        )

        # Nuova concentrazione interpolata
        new_map = loader.get_concentration_map(
            env.time_seconds
        )

        # SOSTITUIAMO completamente i dati
        # della mappa precedente.
        mesh.set_array(
            np.ma.masked_invalid(new_map).ravel()
        )

        # Aggiornamento dei robot
        for i, robot in enumerate(env.robots):

            points[i].set_data(
                [robot.x],
                [robot.y]
            )

            circles[i].center = (
                robot.x,
                robot.y
            )

            history_x[i].append(robot.x)
            history_y[i].append(robot.y)

            trails[i].set_data(
                history_x[i],
                history_y[i]
            )

        frame_idx = int(
            np.searchsorted(
                loader.times,
                env.time_seconds,
                side="right"
            ) - 1
        )

        title = (
            f"Tempo simulato: {env.time_seconds:.0f} s\n"
            f"Frame NetCDF: {frame_idx + 1} | "
            f"Passo robot: {env.step_count} | "
            f"Collisioni: {info['collisions']}"
        )

        if terminated:
            title += "\nINQUINAMENTO RILEVATO!"
            animation.event_source.stop()

        elif truncated:
            title += "\nFINE EPISODIO"
            animation.event_source.stop()

        ax.set_title(title)

    # =========================================
    # 6. AVVIO ANIMAZIONE
    # =========================================

    animation = FuncAnimation(
        fig,
        update,
        frames=range(
            env.max_steps - env.step_count
        ),
        interval=interval_ms,
        blit=False,
        repeat=False,
        cache_frame_data=False
    )

    plt.tight_layout()
    plt.show(block=True)
