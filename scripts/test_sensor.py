
import numpy as np

from src.dataset.catalog import MarineCatalog
from src.dataset.netcdf_loader import MarineNetCDFLoader
from src.robots.sensor import MarineSensor


def main():

    catalog = MarineCatalog()

    scenario = catalog.get_scenario(
        source_id=13,
        wind_id="V0"
    )

    sensor = MarineSensor(
        radius_m=30.0,
        reliability_sigma_m=15.0,
        noise_std_at_robot=0.0
    )

    with MarineNetCDFLoader(scenario) as loader:

        # posizione iniziale del robot (volutamente vicino alla costa)
        robot_x = 621285.0  # float(loader.x[ix])
        robot_y = 4794997.0  # float(loader.y[iy])

        print("Posizione robot:", robot_x, robot_y)

        for t in [0, 10, 60, 120]:

            observation = sensor.observe(
                loader=loader,
                robot_x=robot_x,
                robot_y=robot_y,
                time_seconds=t
            )

            print(f"\n--- TEMPO {t} s ---")

            print(
                "Celle osservate:",
                np.count_nonzero(
                    observation.observed_mask
                )
            )

            print(
                "Celle valide:",
                np.count_nonzero(
                    observation.valid_mask
                )
            )

            print(
                "Ostacoli:",
                np.count_nonzero(
                    observation.obstacle_mask
                )
            )

            print("\nMaschera ostacoli:")
            print(
                observation.obstacle_mask.astype(int)
            )

            print("\nAttendibilità:")
            print(
                np.round(observation.reliability, 2)
            )

            # Nessun ostacolo può essere una
            # misura valida di C, U e V.
            assert not np.any(
                observation.obstacle_mask
                & observation.valid_mask
            )


if __name__ == "__main__":
    main()
