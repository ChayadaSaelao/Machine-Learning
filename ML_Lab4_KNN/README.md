# ML-04-KNN: การจำแนกจังหวะการเต้นของหัวใจจากคลื่น ECG

โปรเจกต์ Python ที่ใช้ K-Nearest Neighbors (KNN) จำแนกคลื่นไฟฟ้าหัวใจ (ECG) ทีละจังหวะ แบ่งเป็น 2 การทดลอง คือ MIT-BIH (5 คลาส) และ PTBDB (ปกติ / ผิดปกติ) ครอบคลุมการโหลดข้อมูล แบ่งข้อมูล ปรับสเกล เลือกค่า K ทดสอบโมเดล และบันทึกผลเป็นไฟล์ `.csv` พร้อมกราฟ

## ข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่า |
| --- | --- |
| แหล่งดาวน์โหลด | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| รูปแบบไฟล์ | CSV ไม่มีหัวคอลัมน์ คอลัมน์ 0-186 คือสัญญาณ คอลัมน์ 187 คือคลาส |
| Feature | ค่าสัญญาณ 187 ค่าต่อหนึ่งจังหวะ (อยู่ในช่วง 0-1 และเติม 0 ท้ายสัญญาณ) ไม่สร้าง Feature เพิ่ม |
| ค่าที่หายไป | ไม่มี |
| การปรับสเกล | StandardScaler คำนวณจากชุด Train เท่านั้น |
| อัลกอริทึม | KNeighborsClassifier ระยะทางแบบ Euclidean โหวตน้ำหนักเท่ากัน |
| Baseline | DummyClassifier ที่ทายคลาสที่พบมากที่สุดเสมอ |
| ค่า K ที่ทดลอง | 3, 5, 7, 11, 15, 21 เลือกจาก macro F1 ของชุด Validation |

## โครงสร้างโปรเจกต์

```text
ML_Lab4_KNN/
|-- KNN_main.py             ## รันทั้งโปรเจกต์
|-- _code/
|   |-- prepare_data.py     ## อ่านและแบ่งข้อมูล
|   |-- train_knn.py        ## ปรับสเกล เลือก K และประเมินผล
|   `-- plot_results.py     ## ตารางสรุปและกราฟ
|-- _data/                  ## ไฟล์ CSV (ไม่เก็บใน Git)
|-- _evaluation/            ## ค่าประเมินและผลการเลือก K
|-- _plot_result/           ## กราฟ
|-- _result/                ## ผลทำนายของชุด Test
|-- requirements.txt
`-- README.md
```

### การแบ่งข้อมูล

| การทดลอง | ไฟล์ | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| MIT-BIH | `mitbih_train.csv`, `mitbih_test.csv` | 70,043 | 17,511 | 21,892 |
| PTBDB | `ptbdb_normal.csv`, `ptbdb_abnormal.csv` | 8,727 | 2,909 | 2,909 |

- MIT-BIH ใช้ไฟล์ Test ที่ให้มา และแบ่ง 20% ของไฟล์ Train เป็น Validation
- PTBDB ลบแถวซ้ำ 7 แถว แล้วแบ่ง 60 / 20 / 20
- ทั้งสองชุดแบ่งแบบสุ่มโดยรักษาสัดส่วนคลาส (`random_state=42`)

### ความหมายของคลาส

| การทดลอง | คลาส | รหัส | ความหมาย | จำนวนในชุด Test |
| --- | --- | ---: | --- | ---: |
| MIT-BIH | N | 0 | จังหวะปกติและกลุ่มที่จัดรวมกับปกติ | 18,118 |
| MIT-BIH | S | 1 | จังหวะผิดปกติที่เกิดเหนือหัวใจห้องล่าง | 556 |
| MIT-BIH | V | 2 | จังหวะผิดปกติจากหัวใจห้องล่าง | 1,448 |
| MIT-BIH | F | 3 | จังหวะผสม (Fusion) | 162 |
| MIT-BIH | Q | 4 | จังหวะที่จำแนกไม่ได้หรือกลุ่มอื่น | 1,608 |
| PTBDB | Normal | 0 | ปกติ | 809 |
| PTBDB | Abnormal | 1 | ผิดปกติ | 2,100 |

## ผลการจำแนก

Precision, Recall และ F1 ในตารางรวมเป็นค่าเฉลี่ยแบบ macro (ทุกคลาสมีน้ำหนักเท่ากัน)

| การทดลอง | K | Accuracy | Precision | Recall | F1 | Baseline Accuracy | Baseline F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIT-BIH 5 คลาส | 3 | 0.9738 | 0.9122 | 0.8305 | 0.8667 | 0.8276 | 0.1811 |
| PTBDB 2 คลาส | 3 | 0.9257 | 0.9029 | 0.9159 | 0.9090 | 0.7219 | 0.4192 |

ทั้งสองการทดลองได้ผลดีกว่า Baseline แต่เป็นโจทย์คนละแบบ จึงไม่ควรนำคะแนนมาเทียบกันโดยตรง

![KNN เทียบกับ Baseline](_plot_result/experiment_comparison.png)

### ผลรายคลาส: MIT-BIH

| คลาส | Precision | Recall | F1 | จำนวน |
| --- | ---: | ---: | ---: | ---: |
| N | 0.9786 | 0.9942 | 0.9863 | 18,118 |
| S | 0.8873 | 0.6511 | 0.7510 | 556 |
| V | 0.9328 | 0.8916 | 0.9117 | 1,448 |
| F | 0.7681 | 0.6543 | 0.7067 | 162 |
| Q | 0.9942 | 0.9614 | 0.9776 | 1,608 |

- คลาส F ยากที่สุด (F1 = 0.7067) จาก 162 จังหวะ ถูกทายเป็น N 37 จังหวะ และเป็น V 18 จังหวะ
- คลาส S จาก 556 จังหวะ ถูกทายเป็น N 178 จังหวะ (32.0%)

### ผลรายคลาส: PTBDB

| คลาส | Precision | Recall | F1 | จำนวน |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.8476 | 0.8937 | 0.8700 | 809 |
| Abnormal | 0.9582 | 0.9381 | 0.9480 | 2,100 |

- จังหวะผิดปกติถูกทายว่าปกติ 130 จาก 2,100 (6.2%)
- จังหวะปกติถูกทายว่าผิดปกติ 86 จาก 809 (10.6%)

### Confusion Matrix

แต่ละแถว (คลาสจริง) คิดเป็น 100%

![Confusion Matrix](_plot_result/confusion_matrices.png)

## การเลือกค่า K

ค่าในตารางคือ macro F1 ของชุด Validation

| K | MIT-BIH | PTBDB |
| ---: | ---: | ---: |
| 3 | **0.8804** | **0.9035** |
| 5 | 0.8735 | 0.8873 |
| 7 | 0.8660 | 0.8843 |
| 11 | 0.8522 | 0.8644 |
| 15 | 0.8449 | 0.8569 |
| 21 | 0.8380 | 0.8400 |

คะแนนลดลงเมื่อ K มากขึ้น ทั้งสองการทดลองจึงเลือก K = 3 ซึ่งเป็นค่าน้อยที่สุดที่ทดลอง จึงยังสรุปไม่ได้ว่าเป็นค่าที่ดีที่สุด ควรลอง K = 1 เพิ่ม

![ผลของค่า K](_plot_result/k_comparison.png)

### 1. ตั้งค่าสภาพแวดล้อม

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้ง packages

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ชุดข้อมูล

ดาวน์โหลดจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วแตก zip วางไฟล์ไว้ที่:

```text
data_/mitbih_train.csv
data_/mitbih_test.csv
data_/ptbdb_normal.csv
data_/ptbdb_abnormal.csv
```

### 4. รันโปรเจกต์

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe KNN_main.py
```

## สรุป

KNN ที่ K = 3 ได้ Accuracy 97.38% และ macro F1 86.67% บน MIT-BIH และได้ Accuracy 92.57% และ macro F1 90.90% บน PTBDB โดยใช้ค่าสัญญาณดิบที่ปรับสเกลแล้วเท่านั้น จุดอ่อนหลักคือคลาส S และ F ของ MIT-BIH ซึ่งมี Recall ประมาณ 65% การพัฒนาต่อควรลองค่า K และน้ำหนักการโหวตเพิ่มเติม และประเมินโดยแยกผู้ป่วยหากมีข้อมูล

## อ้างอิง

[1] Fazeli, S. [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat). Kaggle.

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). [ECG Heartbeat Classification: A Deep Transferable Representation](https://arxiv.org/abs/1805.00794).

[3] PhysioNet: MIT-BIH Arrhythmia Database และ PTB Diagnostic ECG Database
