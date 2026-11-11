
import numpy as np

from src.dataset.catalog import MarineCatalog
from src.environment.marine_environment import MarineEnvironment


def main():

    # Scenario da utilizzare
    source_id = 13
    wind_id = "V0"

    catalog = MarineCatalog()

    scenario = catalog.get_scenario(
        source_id,
        wind_id
    )

    # Creiamo un ambiente con registrazione attiva
    env = MarineEnvironment(
        scenario=scenario,
        num_robots=3,
        dt_seconds=10.0,
        speed_mps=1.0,
        concentration_threshold=0.5,
        max_steps=180,
        record_episode=True,
        seed=42
    )

    rng = np.random.default_rng(123)

    try:
        env.reset(
            start_time_seconds=0 * 3600
        )

        # Simulazione senza grafica
        while not env.done:

            actions = rng.integers(
                0, 9, size=3
            ).tolist()

            _, reward, terminated, truncated, info = (
                env.step(actions)
            )

        print("Simulazione terminata.")
        print("Passi:", env.step_count)
        print("Successo:", info["success"])

        # Salviamo l'episodio
        env.recorder.save(
            path="../../output/episodes/test_episode.npz",
            source_id=source_id,
            wind_id=wind_id
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()
