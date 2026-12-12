"""Write examples/data/demand.csv: simulated demand in the long CSV layout that
configs/csv_example.yaml reads (instance, entity, x1, x2, demand, budget)."""

from pathlib import Path

from dfl.data import save_csv_long
from dfl.simulators import heteroskedastic_demand

if __name__ == "__main__":
    ds = heteroskedastic_demand(n_instances=500, n_entities=10, seed=42)
    path = Path(__file__).parent / "data" / "demand.csv"
    save_csv_long(ds, path, feature_names=["x1", "x2"], target_name="demand")
    print(f"wrote {path} ({len(ds)} instances x {ds.Y.shape[1]} entities)")
