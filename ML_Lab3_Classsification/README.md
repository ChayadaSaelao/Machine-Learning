# ML-03-Classification

ECG Heartbeat Classification เป็นโปรเจกต์ Python ที่ใช้ Decision Tree จำแนกจังหวะการเต้นของหัวใจจากสัญญาณ ECG ครอบคลุมตั้งแต่การโหลดข้อมูล การสร้างกราฟ EDA การแบ่งข้อมูล การเทรนโมเดล การปรับพารามิเตอร์ และการทดสอบ ผลลัพธ์ถูกบันทึกเป็นไฟล์ `.csv` และกราฟ `.png`

### ข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
|---|---|
| Dataset | [ECG Heartbeat Categorization (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| ไฟล์ข้อมูล | `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv`, `ptbdb_abnormal.csv` |
| ลักษณะข้อมูล | 1 แถว = 1 จังหวะการเต้นของหัวใจ มีสัญญาณ 187 จุด และคอลัมน์สุดท้ายเป็น Label |
| Features | สัญญาณ 187 จุด (`t0`–`t186`) ใช้เป็น feature ตรง ๆ ไม่สกัด feature เพิ่ม |
| MIT-BIH | 5 คลาส: N, S, V, F, Q ใช้ train/test ตามที่ Kaggle แบ่งมาให้ (train 87,554 / test 21,892 แถว) |
| PTB-DB | 2 คลาส: Normal, Abnormal รวมไฟล์ normal + abnormal (14,552 แถว) แล้วแบ่ง 80/20 แบบ stratified (train 11,641 / test 2,911 แถว) |
| Random seed | `random_state=42` ทุกขั้นตอน |
| Algorithm | `DecisionTreeClassifier` |
| Models | Baseline (ค่า default) และ Tuned (GridSearchCV) |
| Tuning | GridSearchCV, 5-fold stratified CV, 30 ชุดพารามิเตอร์, scoring = **F1 (macro)** |
| Metrics | Accuracy, Precision, Recall, F1 (macro), confusion matrix |

**เหตุผลที่เลือก F1 (macro):** ข้อมูลไม่สมดุลมาก โดยเฉพาะ MIT-BIH ที่คลาส N (จังหวะปกติ) มีมากกว่าคลาส F ประมาณ 100 เท่า ถ้าใช้ accuracy เลือกโมเดล โมเดลที่ทายแต่คลาสใหญ่ก็ได้คะแนนสูงได้ F1 (macro) ให้น้ำหนักทุกคลาสเท่ากัน จึงเหมาะกว่า

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── run_proj.py           # รันทั้งโปรเจกต์
├── config.py             # ค่าที่ใช้ร่วมกัน (path, seed, features, classes)
├── load_data.py          # Step 1: csv -> result_csv/01_data_summary.csv
├── plot_data.py          # Step 2: กราฟ EDA -> result_plot/02_*.png
├── preprocess.py         # Step 3: แบ่ง train/test -> result_csv/train_<dataset>.csv, test_<dataset>.csv
├── decision_tree.py      # Step 4: baseline -> result_csv/04_*.csv, model/dt_base_<dataset>.pkl
├── fine_tune.py          # Step 5: GridSearchCV -> result_csv/05_*.csv, result_plot/05_*.png, model/dt_best_<dataset>.pkl
├── dt_test.py            # Step 6: ทดสอบและเปรียบเทียบ -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # แพ็กเกจ Python
├── data_/                # ข้อมูลดิบ (ต้องดาวน์โหลดเอง)
├── result_csv/           # ไฟล์ผลลัพธ์ .csv (สร้างอัตโนมัติ)
├── result_plot/          # ไฟล์กราฟ .png (สร้างอัตโนมัติ)
└── model/                # โมเดลที่บันทึกไว้ .pkl (สร้างอัตโนมัติ)
```

แต่ละไฟล์รันแยกได้ ถ้าไฟล์ใดต้องใช้ผลจากขั้นก่อนหน้า (ไฟล์ train/test หรือโมเดล) จะรันขั้นนั้นให้อัตโนมัติ

## ขั้นตอนการทำงาน

| Step | ไฟล์ | สิ่งที่ทำ |
|---|---|---|
| 1 | `load_data.py` | อ่าน csv ตั้งชื่อคอลัมน์ และสรุปจำนวนแต่ละคลาสของแต่ละชุดข้อมูล |
| 2 | `plot_data.py` | กราฟแท่งจำนวนแต่ละคลาส และกราฟสัญญาณเฉลี่ยของแต่ละคลาส |
| 3 | `preprocess.py` | แบ่ง train/test แล้วบันทึกเป็น csv |
| 4 | `decision_tree.py` | เทรน Decision Tree แบบ baseline วัด train/test accuracy, depth และจำนวน leaves |
| 5 | `fine_tune.py` | GridSearchCV หาพารามิเตอร์ที่ดีที่สุด พร้อมกราฟ depth curve และ feature importance |
| 6 | `dt_test.py` | ทดสอบ baseline เทียบกับ tuned บน test set พร้อม classification report และ confusion matrix |

## การสำรวจข้อมูล (EDA)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_class_count_mitbih.png" alt="จำนวนแต่ละคลาส MIT-BIH"></td>
    <td align="center" width="50%"><img src="result_plot/02_class_count_ptbdb.png" alt="จำนวนแต่ละคลาส PTB-DB"></td>
  </tr>
  <tr>
    <td align="center"><b>จำนวนจังหวะแต่ละคลาส (MIT-BIH train)</b><br/>คลาส N มีราว 72,000 จังหวะ ส่วน S และ F มีเพียงราว 2,200 และ 640 ข้อมูลไม่สมดุลมาก</td>
    <td align="center"><b>จำนวนจังหวะแต่ละคลาส (PTB-DB)</b><br/>Abnormal ราว 10,500 และ Normal ราว 4,000 (ประมาณ 72% : 28%)</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_mean_beat_mitbih.png" alt="สัญญาณเฉลี่ย MIT-BIH"></td>
    <td align="center" width="50%"><img src="result_plot/02_mean_beat_ptbdb.png" alt="สัญญาณเฉลี่ย PTB-DB"></td>
  </tr>
  <tr>
    <td align="center"><b>สัญญาณเฉลี่ยแต่ละคลาส (MIT-BIH)</b><br/>รูปทรงของแต่ละคลาสต่างกันชัดเจน เช่น Q มีพีคที่ตำแหน่งราว 40 และ 100 ส่วน F ลดลงเป็นศูนย์เร็วหลังตำแหน่ง 75</td>
    <td align="center"><b>สัญญาณเฉลี่ยแต่ละคลาส (PTB-DB)</b><br/>เส้นเฉลี่ยของ Normal และ Abnormal ใกล้กัน ต่างกันหลัก ๆ ที่ช่วงตำแหน่ง 5–75</td>
  </tr>
</table>

## ผลการจำแนก

ค่าทั้งหมดเป็นผลบน test set (คำนวณจาก confusion matrix)

### MIT-BIH (5 คลาส, test 21,892 จังหวะ)

| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---:|---:|---:|---:|
| Decision Tree, baseline | 0.953 | 0.792 | 0.796 | 0.794 |
| Decision Tree, tuned | **0.963** | **0.855** | **0.809** | **0.830** |

| Class (tuned) | จำนวนใน test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| N | 18,118 | 0.975 | 0.985 | 0.980 |
| S | 556 | 0.762 | 0.651 | 0.702 |
| V | 1,448 | 0.892 | 0.870 | 0.881 |
| F | 162 | 0.678 | 0.599 | 0.636 |
| Q | 1,608 | 0.966 | 0.940 | 0.952 |

### PTB-DB (2 คลาส, test 2,911 จังหวะ)

| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---:|---:|---:|---:|
| Decision Tree, baseline | 0.917 | 0.897 | 0.898 | 0.897 |
| Decision Tree, tuned | **0.926** | **0.907** | **0.910** | **0.908** |

| Class (tuned) | จำนวนใน test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 809 | 0.862 | 0.874 | 0.868 |
| Abnormal | 2,102 | 0.951 | 0.946 | 0.949 |

**สรุป:** การปรับพารามิเตอร์ช่วยให้ทุก metric ดีขึ้นทั้งสองชุดข้อมูล บน MIT-BIH F1 (macro) เพิ่มจาก 0.794 เป็น 0.830 โดยคลาสเล็กดีขึ้นชัดที่สุด (S: 0.627 → 0.702, F: 0.563 → 0.636) ส่วนบน PTB-DB F1 (macro) เพิ่มจาก 0.897 เป็น 0.908 สังเกตว่า accuracy ของ MIT-BIH สูงถึง 0.963 แต่ F1 (macro) เพียง 0.830 เพราะคลาส N จำนวนมากดึง accuracy ขึ้น จึงควรดู F1 (macro) และผลรายคลาสควบคู่กัน

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_mitbih_tuned.png" alt="Confusion matrix MIT-BIH (tuned)"></td>
    <td align="center" width="50%"><img src="result_plot/06_confusion_ptbdb_tuned.png" alt="Confusion matrix PTB-DB (tuned)"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix: MIT-BIH (tuned)</b><br/>ข้อผิดพลาดส่วนใหญ่คือจังหวะผิดปกติถูกทายเป็น N เช่น S ถูกทายเป็น N 182 จาก 556, V ถูกทายเป็น N 149 จาก 1,448</td>
    <td align="center"><b>Confusion matrix: PTB-DB (tuned)</b><br/>Normal ทายผิดเป็น Abnormal 102 จาก 809 และ Abnormal ทายผิดเป็น Normal 113 จาก 2,102</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_mitbih_baseline.png" alt="Confusion matrix MIT-BIH (baseline)"></td>
    <td align="center" width="50%"><img src="result_plot/06_confusion_ptbdb_baseline.png" alt="Confusion matrix PTB-DB (baseline)"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix: MIT-BIH (baseline)</b><br/>เทียบกับ tuned: N ที่ถูกทายเป็น S ลดจาก 200 เหลือ 99 และ N ที่ถูกทายเป็น V ลดจาก 154 เหลือ 109</td>
    <td align="center"><b>Confusion matrix: PTB-DB (baseline)</b><br/>ทายถูกรวม 2,670 จาก 2,911 (tuned ถูก 2,696)</td>
  </tr>
</table>

---

## การปรับพารามิเตอร์ (Fine-Tuning)

ช่วงที่ทดสอบ (5 × 3 × 2 = 30 ชุด):

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลต่อโมเดล |
|---|---|---|
| `max_depth` | 8, 12, 16, 20, None | จำกัดความลึกของต้นไม้ ลด overfitting |
| `min_samples_leaf` | 1, 5, 20 | ใบที่ใหญ่ขึ้นทำให้ต้นไม้เรียบขึ้น |
| `criterion` | gini, entropy | เกณฑ์วัดความบริสุทธิ์ของโหนด |

**พารามิเตอร์ที่ดีที่สุด:** ดูใน `result_csv/05_best_params_<dataset>.csv` (กราฟ depth curve แสดงค่า F1 ที่ `max_depth` ต่าง ๆ โดยตรึง `min_samples_leaf` และ `criterion` ไว้ที่ค่าที่ดีที่สุด)

| Dataset | criterion | max_depth | min_samples_leaf | CV F1 (macro) |
|---|---|---|---|---:|
| MIT-BIH | – | 16 | – | ≈ 0.831 |
| PTB-DB | – | 16 | – | ≈ 0.905 |

> ค่า `max_depth` และ CV F1 อ่านจากกราฟ depth curve (จุดสูงสุดของเส้น validation) ส่วนช่อง "–" ให้เติมจากไฟล์ `05_best_params_<dataset>.csv`

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve_mitbih.png" alt="F1 vs max_depth (MIT-BIH)"></td>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve_ptbdb.png" alt="F1 vs max_depth (PTB-DB)"></td>
  </tr>
  <tr>
    <td align="center"><b>F1 vs max_depth: MIT-BIH</b><br/>validation เพิ่มขึ้นจนถึงความลึก 12–16 (≈ 0.83) แล้วคงที่ ขณะที่ train ยังสูงขึ้นจนถึง ≈ 0.94</td>
    <td align="center"><b>F1 vs max_depth: PTB-DB</b><br/>validation สูงสุดที่ความลึก 16 (≈ 0.905) ส่วน train เข้าใกล้ 1.00 แสดงว่าต้นไม้ที่ลึกมากจำข้อมูลเทรน</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_feature_importance_mitbih.png" alt="Feature importance (MIT-BIH)"></td>
    <td align="center" width="50%"><img src="result_plot/05_feature_importance_ptbdb.png" alt="Feature importance (PTB-DB)"></td>
  </tr>
  <tr>
    <td align="center"><b>Feature importance: MIT-BIH</b><br/>ความสำคัญกระจุกอยู่ที่ตำแหน่งต้น ๆ ของจังหวะ โดยตำแหน่ง 3 สูงสุด (≈ 0.18) รองลงมาคือตำแหน่ง 0 และ 1 มีอีกจุดเด่นที่ตำแหน่ง 100 (≈ 0.06)</td>
    <td align="center"><b>Feature importance: PTB-DB</b><br/>ตำแหน่ง 4 สำคัญที่สุด (≈ 0.17) ตามด้วยตำแหน่ง 32 (≈ 0.09) และ 50 (≈ 0.05)</td>
  </tr>
</table>

**ข้อสรุป:** การจำกัดความลึกของต้นไม้เป็นส่วนสำคัญของการปรับโมเดล คะแนน validation ไม่เพิ่มขึ้นอีกหลังความลึกราว 12–16 แต่คะแนน train ยังเพิ่มต่อ ซึ่งเป็นสัญญาณของ overfitting

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งบน Windows

รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์หลักของโปรเจกต์ ใช้ **Python 3.10 แบบ 64-bit**

### 1. เตรียมสภาพแวดล้อม

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งแพ็กเกจ

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ดาวน์โหลดข้อมูล

ดาวน์โหลดจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วแตก zip วางไฟล์ไว้ที่:

```text
data_/mitbih_train.csv
data_/mitbih_test.csv
data_/ptbdb_normal.csv
data_/ptbdb_abnormal.csv
```

ไฟล์ข้อมูลดิบไม่ได้รวมอยู่ใน repository ถ้าไม่พบไฟล์ โปรแกรมจะหยุดพร้อมข้อความแจ้ง path ที่ขาด

### 4. รันโปรเจกต์

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

หรือรันทีละขั้น เช่น

```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe dt_test.py
```

ผลลัพธ์อยู่ใน `result_csv/`, `result_plot/` และ `model/` สรุปคะแนนอยู่ที่ `result_csv/06_compare_models.csv`

## สรุป

Decision Tree ที่ปรับพารามิเตอร์แล้วจำแนกจังหวะหัวใจจากสัญญาณ ECG ดิบ 187 จุดได้ accuracy 96.3% บน MIT-BIH (F1 macro 0.830) และ 92.6% บน PTB-DB (F1 macro 0.908) โดยดีกว่า baseline ทั้งสองชุด คลาสใหญ่อย่าง N, Q และ V จำแนกได้ดี (F1 0.88–0.98) ขณะที่คลาสเล็กอย่าง S และ F ยังยาก (F1 0.70 และ 0.64) เพราะมีตัวอย่างน้อยและมักถูกทายเป็น N Feature ที่สำคัญกระจุกอยู่ช่วงต้นของจังหวะ แนวทางพัฒนาต่อ เช่น สกัด feature จากสัญญาณ (ช่วง QRS, ความกว้างของคลื่น), จัดการข้อมูลไม่สมดุลด้วย `class_weight` หรือ resampling และลองใช้ ensemble เช่น Random Forest

## อ้างอิง

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. *IEEE International Conference on Healthcare Informatics (ICHI)*.

---

⭐ Research • Teaching • Innovation
