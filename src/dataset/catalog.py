
from pathlib import Path
from dataclasses import dataclass
import re


PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "data" / "raw").is_dir()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Impossibile trovare data/raw nelle cartelle superiori allo script."
    )
DATA_ROOT = PROJECT_ROOT / "data" / "raw"

WIND_IDS = ("V0", "V1", "V2", "V3")


@dataclass(frozen=True)
class MarineScenario:
    source_id: int
    wind_id: str
    concentration_file: Path
    currents_file: Path
    wind_file: Path


class MarineCatalog:

    def __init__(self, data_root=DATA_ROOT):
        self.data_root = Path(data_root)

        # Dizionario indicizzato con (sorgente, vento)
        self.scenarios = {}

        self._build_catalog()

    def _build_catalog(self):
        """
        Cerca automaticamente i file e costruisce
        l'elenco degli scenari disponibili.
        """

        for wind_id in WIND_IDS:

            folder = (
                self.data_root
                / f"Output_HD_FaseII_CL2_{wind_id}"
            )

            if not folder.is_dir():
                print(f"Cartella non trovata: {folder}")
                continue

            # File delle concentrazioni
            concentration_files = sorted(
                folder.glob("*_Conc_10mGrid.nc")
            )

            # File delle correnti per questo vento
            current_files = sorted(
                f for f in folder.glob("*.nc")
                if "_U_V_" in f.name.upper()
            )

            if len(current_files) != 1:
                print(
                    f"{wind_id}: atteso un file correnti, "
                    f"trovati {len(current_files)}"
                )
                continue

            currents_file = current_files[0]

            # File del vento
            wind_file = (
                self.data_root
                / "Vento_V0-V3"
                / f"CI_WIND_faseII_{wind_id}.txt"
            )
            if not wind_file.is_file():
                wind_file = self.data_root / f"CI_WIND_faseII_{wind_id}.txt"

            if not wind_file.is_file():
                print(f"File vento non trovato: {wind_file}")
                continue

            for concentration_file in concentration_files:

                match = re.search(
                    r"SRC(\d+)_Conc_10mGrid\.nc$",
                    concentration_file.name,
                    flags=re.IGNORECASE
                )

                if match is None:
                    continue

                source_id = int(match.group(1))
                key = (source_id, wind_id)

                if key in self.scenarios:
                    raise ValueError(
                        f"Scenario duplicato: {key}"
                    )

                scenario = MarineScenario(
                    source_id=source_id,
                    wind_id=wind_id,
                    concentration_file=concentration_file,
                    currents_file=currents_file,
                    wind_file=wind_file
                )

                self.scenarios[key] = scenario

        print(
            f"Catalogo creato: "
            f"{len(self.scenarios)} scenari disponibili."
        )

    def get_scenario(self, source_id, wind_id):
        """
        Restituisce uno scenario specifico.
        """

        wind_id = wind_id.upper()
        key = (int(source_id), wind_id)

        if key not in self.scenarios:
            raise KeyError(
                f"Scenario non disponibile: {key}"
            )

        return self.scenarios[key]

    def get_all_scenarios(self):
        """
        Restituisce tutti gli scenari disponibili.
        """
        return list(self.scenarios.values())

    def get_source_ids(self):
        """
        Restituisce gli identificativi delle sorgenti.
        """
        return sorted({
            scenario.source_id
            for scenario in self.scenarios.values()
        })


if __name__ == "__main__":

    catalog = MarineCatalog()

    print("\nSorgenti disponibili:")
    print(catalog.get_source_ids())

    if (13, "V0") in catalog.scenarios:

        scenario = catalog.get_scenario(13, "V0")

        print("\nScenario selezionato:")
        print("Sorgente:", scenario.source_id)
        print("Vento:", scenario.wind_id)

        print(
            "Concentrazione:",
            scenario.concentration_file
        )

        print(
            "Correnti:",
            scenario.currents_file
        )

        print(
            "Vento:",
            scenario.wind_file
        )
