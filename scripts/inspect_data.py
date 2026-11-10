from pathlib import Path
from collections import defaultdict
import re

import xarray as xr


# Cerca la radice anche se lo script viene spostato in un'altra sottocartella.
PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "data" / "raw").is_dir()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Impossibile trovare data/raw nelle cartelle superiori allo script."
    )

# Cartella con i dati originali
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

WINDS = ["V0", "V1", "V2", "V3"]


def inspect_files():
    scenarios = defaultdict(list)
    currents = {}

    print("\n=== ANALISI DATASET MARINE MAPPO ===")

    for wind in WINDS:
        folder = DATA_ROOT / f"Output_HD_FaseII_CL2_{wind}"

        if not folder.is_dir():
            print(f"\n{wind}: cartella non trovata: {folder}")
            continue

        nc_files = sorted(folder.glob("*.nc"))

        for file in nc_files:
            name = file.name

            # File concentrazione: una sorgente per file
            match = re.search(
                r"SRC(\d+)_Conc_10mGrid\.nc$",
                name,
                flags=re.IGNORECASE
            )

            if match:
                source_id = int(match.group(1))
                scenarios[wind].append((source_id, file))

            # File delle correnti
            elif "_U_V_" in name.upper():
                if wind in currents:
                    print(f"ATTENZIONE: più file correnti per {wind}")

                currents[wind] = file

        print(f"\nScenario {wind}")
        print(f"  File .nc trovati: {len(nc_files)}")
        print(f"  Sorgenti: {len(scenarios[wind])}")
        print(f"  Correnti: {currents.get(wind, 'NON TROVATE')}")

    # Controlliamo i file del vento
    wind_folder = DATA_ROOT / "Vento_V0-V3"
    wind_files = sorted(set(DATA_ROOT.glob("CI_WIND*.txt")) | set(
        list(wind_folder.rglob("*.txt"))
        if wind_folder.is_dir()
        else []
    ))

    print(f"\nFile del vento trovati: {len(wind_files)}")

    # Controlliamo il CSV delle sorgenti
    source_csv = DATA_ROOT / "Coordinate_Sorgenti_FaseII.csv"
    print(f"CSV sorgenti presente: {source_csv.exists()}")

    total = sum(len(files) for files in scenarios.values())
    print(f"\nTotale scenari concentrazione: {total}")

    # Ispezioniamo un singolo file, senza caricare tutto
    sample = next(
        (files[0][1] for files in scenarios.values() if files),
        None
    )

    if sample is None:
        print("\nNessun file concentrazione trovato.")
        return

    print(f"\n=== ESEMPIO NETCDF ===")
    print(f"File: {sample.name}")

    with xr.open_dataset(sample) as ds:
        print("\nDimensioni:")
        print(dict(ds.sizes))

        print("\nVariabili:")
        for name, var in ds.data_vars.items():
            print(f"  {name}")
            print(f"    Dimensioni: {var.dims}")
            print(f"    Shape: {var.shape}")
            print(f"    Attributi: {var.attrs}")

        if "time" in ds.coords:
            time = ds["time"]
            print("\nTempo:")
            print("  Numero istanti:", time.size)
            print("  Primo:", time.values[0])
            print("  Ultimo:", time.values[-1])

            if time.size > 1:
                print(
                    "  Intervallo iniziale:",
                    time.values[1] - time.values[0]
                )

    # Ispezioniamo anche il primo file delle correnti
    if currents:
        current_file = next(iter(currents.values()))

        print("\n=== ESEMPIO CORRENTI ===")
        print("File:", current_file.name)

        with xr.open_dataset(current_file) as ds:
            print("Dimensioni:", dict(ds.sizes))

            for name, var in ds.data_vars.items():
                print(f"  {name}: {var.dims}, {var.shape}")


if __name__ == "__main__":
    inspect_files()
