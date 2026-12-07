# 🎮 Steam Games Market Analytics & AI Success Predictor
**Mini Project 1: Data Visualization and Analytics**  
รายวิชา 2569-2 คคพ.68-1 Selected Topics in Computer Software (ภาคการศึกษาที่ 2/2569)  
ผู้จัดทำ: **นายวงศ์รพี ศิริวารินทร์** (Mr. WONGRAPEE SILIWARIN) | รหัสนักศึกษา: `056860405034-0`  
สาขาวิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มหาวิทยาลัยเทคโนโลยีราชมงคลพระนคร (RMUTP)

---

## โครงสร้างโปรเจกต์ (Project Structure)

```text
steam-game-analytics/
├── docs/
│   └── 01_dataset_and_project_overview.md   # เอกสารข้อ 1: แหล่งที่มา Dataset, กลุ่มเป้าหมาย, วัตถุประสงค์
├── notebooks/
│   └── Steam_Game_Analytics_MiniProject1.ipynb  # เอกสารข้อ 2.1–2.5: Google Colab Notebook ฉบับสมบูรณ์
├── dashboard/
│   └── app.py                               # เอกสารข้อ 2.6: Interactive Dashboard (Streamlit + Plotly)
├── .streamlit/
│   └── config.toml                          # ธีมสีของ Dashboard (Teal/Emerald เข้าชุดกับโปสเตอร์)
├── data/                                    # วาง steam_games_cleaned.csv ที่ส่งออกจาก Colab
├── models/                                  # วาง best_steam_model.joblib & model_metadata.json ที่ส่งออกจาก Colab
├── requirements.txt                         # ไลบรารีสำหรับ Streamlit Cloud / รันในเครื่อง
└── README.md
```

---

## ขั้นตอนการใช้งานและการส่งงาน (Step-by-Step Guide)

### ขั้นที่ 1: รัน Notebook บน Google Colab (Deliverable 1 & 2)
1. เปิด [Google Colab](https://colab.research.google.com/) แล้วอัปโหลดไฟล์ `notebooks/Steam_Game_Analytics_MiniProject1.ipynb`
2. แก้ไข `[ชื่อ-นามสกุลนักศึกษา]`, `[รหัสนักศึกษา]`, `[สาขาวิชา]`, `[คณะ]` ในเซลล์แรก
3. กด **Runtime → Run all** (ใช้เวลาราว 2–4 นาทีในการดาวน์โหลดข้อมูลจาก Hugging Face, สร้างกราฟ, และเทรน 4 โมเดล)
4. เมื่อรันครบทุกเซลล์ ให้ดาวน์โหลดไฟล์ที่สร้างขึ้นจากแผง Files ด้านซ้ายของ Colab (หรือเปิด comment บรรทัด `files.download(...)` ในเซลล์สุดท้าย):
   - `data/steam_games_cleaned.csv` → ใช้ส่งใน **Deliverable 1** (คู่กับ `docs/01_dataset_and_project_overview.md`)
   - `models/best_steam_model.joblib` และ `models/model_metadata.json` → ใช้เชื่อมต่อกับ Dashboard
   - รูปภาพในโฟลเดอร์ `figures/` (`01_` ถึง `07_`) → นำไปใส่ใน **สไลด์นำเสนอ (Deliverable 4)** และ **โปสเตอร์ (Deliverable 5)**
5. กดปุ่ม **Share** บน Google Colab ตั้งสิทธิ์เป็น *"ทุกคนที่มีลิงก์สามารถดูได้"* เพื่อคัดลอก URL ส่งพร้อมไฟล์ `.ipynb` ใน **Deliverable 2**

### ขั้นที่ 2: Deploy Interactive Dashboard ฟรีบน Streamlit Community Cloud (Deliverable 3)
1. นำโฟลเดอร์โปรเจกต์นี้ (พร้อมไฟล์ `data/steam_games_cleaned.csv`, `models/best_steam_model.joblib`, `models/model_metadata.json` ที่ดาวน์โหลดจาก Colab) อัปโหลดขึ้น GitHub Repository ของคุณ (ตั้งเป็น Public)
2. เข้าเว็บไซต์ [share.streamlit.io](https://share.streamlit.io/) ล็อกอินด้วย GitHub
3. กด **Create app → Deploy a public app from GitHub**
   - **Repository:** เลือก Repository ของคุณ
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
4. กด **Deploy!** รอ 1–2 นาที จะได้ **URL ของ Dashboard** ที่อาจารย์สามารถเปิดใช้งานได้จริง ส่งคู่กับไฟล์ `dashboard/app.py` ใน **Deliverable 3**

### รัน Dashboard ทดสอบในเครื่อง (กรณีมี Python ติดตั้งอยู่)
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```
