from pathlib import Path
ROOT = Path(__file__).parent
DATA = ROOT / "DATASET"
RES = ROOT / "results"; FIG = ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
SEED = 42
N_PER_DATASET = 20000      # stratified sample (keep runtime short); None = use all
