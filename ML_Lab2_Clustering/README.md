# ML Lab 2: ECG Heartbeat Clustering ด้วย K-Means

ECG Clustering เป็นโปรเจกต์ Python ที่ใช้ K-Means จัดกลุ่มจังหวะการเต้นของหัวใจ (heartbeat) จากรูปร่างของสัญญาณ ECG ครอบคลุมการโหลดข้อมูล การกรองสัญญาณ การสกัด features การจัดกลุ่ม การประเมินผล และการปรับ parameter โดยบันทึกผลเป็นไฟล์ .csv และแสดงผลด้วยกราฟ

## ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
|---|---|
| ชุดข้อมูล | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| ตัวอย่างข้อมูล | 1 แถว = 1 heartbeat สุ่มแบบ stratified เหลือ 20,000 แถวต่อ dataset (`N_PER_DATASET`) |
| ความยาวของ beat | 187 จุด, sampling 125 Hz, ค่าถูก scale เป็น 0–1 |
| ชุดย่อย (ไฟล์) | **MIT-BIH** (`mitbih_train.csv`, `mitbih_test.csv`): 0 = N ปกติ · 1 = S supraventricular · 2 = V ventricular · 3 = F fusion · 4 = Q ไม่ทราบ<br>**PTB-DB** (`ptbdb_normal.csv`, `ptbdb_abnormal.csv`): 0 = ปกติ · 1 = ผิดปกติ |
| Preprocessing | Savitzky–Golay smoothing filter (window 7, order 3) |
| Features | 26 features: mean, std, skewness, kurtosis, ตำแหน่ง peak, energy, สัดส่วนช่วงศูนย์, ความยาว beat, จำนวน peaks, prominence สูงสุด, slope สูงสุด/เฉลี่ย + พลังงาน FFT 6 แถบ + ค่าเฉลี่ย 8 ช่วงของสัญญาณ |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, n_init = 20, random_state = 42 |
| Models | k = 5 (MIT-BIH, คลาส N/S/V/F/Q) และ k = 2 (PTB-DB, ปกติ vs ผิดปกติ) |
| การเลือก k | Elbow method (inertia) + silhouette score, k = 2–10 |
| Visualization | PCA ลดเหลือ 2 มิติ (PC1 + PC2 อธิบายความแปรปรวนได้ XX%) |

> Label **ไม่ได้ถูกใช้** ในการจัดกลุ่ม ใช้เฉพาะตอนประเมินผล (ARI, NMI, purity) เท่านั้น

## โครงสร้างโปรเจกต์

```
ML_Lab2_Clustering/
├── k_cluster_run.py    # รันทั้งโปรเจกต์
├── config.py           # path, seed, ขนาดตัวอย่าง
├── load_data.py        # Step 1: CSV -> results/ecg_raw.csv
├── preprocess.py       # Step 2: กรองสัญญาณ + สร้างฟีเจอร์ -> results/ecg_features.csv
├── k_mean.py           # Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py       # Step 4: วัดผล -> results/evaluation.csv
├── tune_kmean.py       # Step 5: ปรับพารามิเตอร์ -> results/tuning_kmeans.csv
├── plot_result.py      # Step 6: อ่าน csv -> figures/*.png
├── requirements.txt    # Python packages
├── Overview_data.txt   # คำอธิบายชุดข้อมูล
├── DATASET/            # ไฟล์ CSV ดิบ 4 ไฟล์
├── results/            # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/            # รูป .png ทั้งหมด
```

## ผลการจัดกลุ่ม

| Model | เปรียบเทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---|---|---|---|---|
| K-Means, k = 5 | MIT-BIH คลาส N/S/V/F/Q (n = 20,000) | 0.223 | 1.387 | 0.040 | 0.091 | 0.828 |
| K-Means, k = 2 | PTB-DB ปกติ vs ผิดปกติ (n = 14,552) | 0.333 | 1.263 | -0.006 | 0.047 | 0.722 |

**สรุป:** K-Means (k = 5) บน features ที่สกัดมา แยกคลาสของ MIT-BIH ได้ไม่ดี โดย ARI = 0.040 และ NMI = 0.091 ใกล้ศูนย์ ส่วนค่า Purity 0.828 **ไม่ได้บ่งบอกว่าจัดกลุ่มได้ดี** เพราะเท่ากับสัดส่วนของคลาส N (Normal) ในข้อมูลพอดี (16,554 จาก 20,000 แถว = 82.77%) ซึ่งทุก cluster มี N เป็นคลาสส่วนใหญ่

### ตารางความสัมพันธ์ cluster × label

| Cluster | จำนวน | N | S | V | F | Q |
|---|---|---|---|---|---|---|
| 0 | 3,801 | 3,694 | 66 | 12 | 10 | 19 |
| 1 | 5,688 | 5,206 | 80 | 221 | 104 | 77 |
| 2 | 777 | 527 | 61 | 185 | 3 | 1 |
| 3 | 7,530 | 6,071 | 261 | 537 | 28 | 633 |
| 4 | 2,204 | 1,056 | 40 | 367 | 2 | 739 |

Cluster 0 และ 1 เป็น beat ปกติเกือบทั้งหมด (97% และ 92%) ส่วน cluster 4 มีสัดส่วนคลาส Q สูงสุด (34%, รวมประมาณครึ่งหนึ่งของ Q ทั้งหมด) และ cluster 2 มีสัดส่วนคลาส V สูงสุด (24%)

### PTB-DB (k = 2): ตารางความสัมพันธ์ cluster × label

| Cluster | จำนวน | Normal (0) | Abnormal (1) |
|---|---|---|---|
| 0 | 9,158 | 3,285 | 5,873 |
| 1 | 5,394 | 761 | 4,633 |

PTB-DB มีข้อมูลทั้งหมด 14,552 แถว (ไม่ถึง 20,000 จึงไม่ถูกสุ่มลด) Purity 0.722 เท่ากับสัดส่วนคลาส Abnormal (10,506 จาก 14,552 = 72.2%) พอดี ส่วน ARI ติดลบเล็กน้อย (-0.006) แปลว่า cluster ไม่สอดคล้องกับ label จริงเลย แม้ silhouette (0.333) จะสูงกว่ากรณี MIT-BIH ก็ตาม แต่ silhouette วัดแค่ความกระชับของ cluster ไม่ได้วัดว่าตรงกับ label

### กราฟผลลัพธ์

| กราฟ | ไฟล์ |
|---|---|
| Elbow + silhouette | `figures/elbow_silhouette.png` |
| PCA: label จริง vs K-Means | `figures/pca_clusters.png` |
| รูปคลื่นเฉลี่ยของแต่ละ cluster | `figures/cluster_waveforms.png` |
| สัดส่วน label ในแต่ละ cluster | `figures/cluster_label_heatmap.png` |
| Tuning: คะแนนที่ดีที่สุดต่อค่า k | `figures/tuning.png` |

<p align="center">
  <img src="figures/pca_clusters.png" width="800" alt="PCA: label จริง vs K-Means"><br>
  <b>PCA: label จริง vs K-Means</b><br>
  <i>Cluster แบ่งตามรูปร่างและความยาวของ beat แต่ label จริงซ้อนทับกันมาก เพราะคลาส N กระจายอยู่ทุกบริเวณ</i>
</p>

## การปรับ Parameter ของ K-Means (Fine-Tuning)

ผลด้านล่างเป็นของ MIT-BIH

| Parameter | ค่าที่ทดลอง | ผลต่อผลลัพธ์ |
|---|---|---|
| `n_clusters` | 3, 4, 5, 6, 7, 8 | k = 3 ได้ silhouette สูงสุด (0.270) และ k = 4 ได้ ARI สูงสุด (0.074) ส่วน k = 5 ซึ่งเท่ากับจำนวนคลาสจริง silhouette ลดลงเหลือ 0.223 และ ARI 0.040 |
| `init` | k-means++, random | แทบไม่ต่างกัน (silhouette เฉลี่ย 0.2413 vs 0.2409) |
| `n_init` | 10, 30 | แทบไม่ต่างกัน (silhouette เฉลี่ย 0.2414 vs 0.2407) |
| `algorithm` | lloyd, elkan | ได้ผลเหมือนกันทุกประการ |

ค่า ARI ของทุกการทดลองไม่เกิน 0.075 แปลว่าการปรับ parameter ไม่ช่วยให้ cluster ตรงกับ label จริงมากขึ้น

ผลทั้งหมด (48 การทดลอง เรียงตาม silhouette) อยู่ใน `results/tuning_kmeans.csv`

## การติดตั้งบน Windows

รันคำสั่ง PowerShell ต่อไปนี้จาก root ของโปรเจกต์ โดยใช้ **Python 3.10 แบบ 64-bit**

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

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้ววางไฟล์ทั้งสี่ไว้ที่นี่:

```
ECG-Dataset/mitbih_train.csv, ECG-Dataset/mitbih_test.csv, ECG-Dataset/ptbdb_normal.csv, ECG-Dataset/ptbdb_abnormal.csv
```

### 4. รันโปรเจกต์

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py            # MIT-BIH (k = 5) ค่าเริ่มต้น
.\.venv\Scripts\python.exe k_cluster_run.py ptbdb      # PTB-DB (k = 2)
```

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)


## สรุป

K-Means จัดกลุ่ม beat ตามรูปร่างและความยาวของสัญญาณได้ แต่ไม่สอดคล้องกับ label จริงทั้งสองชุดข้อมูล บน MIT-BIH (k = 5) ได้ ARI 0.040 และ NMI 0.091 ส่วนบน PTB-DB (k = 2) ได้ ARI -0.006 และ NMI 0.047 ค่า Purity ของทั้งสองชุด (0.828 และ 0.722) เท่ากับสัดส่วนของคลาสที่มากที่สุดพอดี จึงไม่ได้บ่งบอกว่าจัดกลุ่มได้ดี สาเหตุส่วนหนึ่งคือข้อมูลไม่สมดุล และ features ที่ใช้อาจยังไม่จับความต่างระหว่างคลาสได้ แนวทางปรับปรุง เช่น สกัด features ที่เจาะจงกับรูปร่างของ QRS complex เพิ่ม ใช้ข้อมูลสมดุลคลาส หรือลองอัลกอริทึมอื่นที่ไม่ใช่ K-Means

บน MIT-BIH การเลือก k ก็ไม่ชัดเจน เพราะ elbow ไม่มีจุดหักชัดเจน และ silhouette สูงสุดที่ k = 3 (0.270) ส่วน `init`, `n_init` และ `algorithm` ไม่เปลี่ยนผลอย่างมีนัยสำคัญ

## เอกสารอ้างอิง

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In 2018 IEEE International Conference on Healthcare Informatics (ICHI), pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 20(3), pp. 45–50.

[3] Fazeli, S. (2018). ECG Heartbeat Categorization Dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/shayanfazeli/heartbeat