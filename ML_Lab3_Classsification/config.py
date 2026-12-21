"""ค่าที่ใช้ร่วมกันทุกไฟล์"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).parent
DATA = ROOT / "data_"
CSV, PLOT, MODEL = ROOT / "result_csv", ROOT / "result_plot", ROOT / "model"
for d in (CSV, PLOT, MODEL):
    d.mkdir(exist_ok=True)

SEED = 42
FEATURES = [f"t{i}" for i in range(187)]          # สัญญาณ 187 จุด ใช้เป็น feature ตรง ๆ
CLASSES = {"mitbih": ["N", "S", "V", "F", "Q"], "ptbdb": ["Normal", "Abnormal"]}
