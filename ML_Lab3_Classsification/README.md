# ML-03-Classification

ECG Heartbeat Classification ใช้ Decision Tree จำแนกจังหวะการเต้นของหัวใจ

| หัวข้อ | รายละเอียด |
|---|---|
| Dataset | [ECG Heartbeat Categorization](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Features | สัญญาณ 187 จุด (ไม่สกัด feature เพิ่ม) |
| MIT-BIH | 5 คลาส N, S, V, F, Q ใช้ train/test ตามไฟล์ของ Kaggle |
| PTB-DB | 2 คลาส Normal, Abnormal แบ่ง 80/20 แบบ stratified |
| Models | Baseline และ Tuned (GridSearchCV 5-fold, 30 ชุด, F1 macro) |
| Metrics | Accuracy, Precision, Recall, F1 (macro), confusion matrix |

## Project Structure

```text
ML-03-Classification/
├── run_proj.py       # รันทั้งโปรเจกต์
├── config.py         # ค่าที่ใช้ร่วมกัน
├── load_data.py      # Step 1
├── plot_data.py      # Step 2
├── preprocess.py     # Step 3
├── decision_tree.py  # Step 4
├── fine_tune.py      # Step 5
├── dt_test.py        # Step 6
├── requirements.txt
└── data_/            # mitbih_train.csv, mitbih_test.csv, ptbdb_normal.csv, ptbdb_abnormal.csv
```

## วิธีรัน

```powershell
python -m pip install -r requirements.txt
python run_proj.py
```

ผลอยู่ใน `result_csv/`, `result_plot/` และ `model/` สรุปคะแนนอยู่ที่ `result_csv/06_compare_models.csv`
