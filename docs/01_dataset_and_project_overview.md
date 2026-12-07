# Mini Project 1: การวิเคราะห์ตลาดเกมบนแพลตฟอร์ม Steam และแบบจำลองจำแนกแนวโน้มความพึงพอใจของผู้เล่น
**(Steam Games Market Analytics and Player Satisfaction Classification)**

- **รายวิชา:** 2569-2 คคพ.68-1 Selected Topics in Computer Software (ภาคการศึกษาที่ 2/2569)
- **หัวข้อโครงงาน:** Mini Project 1: Data Visualization and Analytics
- **อาจารย์ผู้สอน:** ผู้ช่วยศาสตราจารย์ ดร. วีรวรรณ จันทนะทรัพย์
- **ผู้จัดทำ:** นายวงศ์รพี ศิริวารินทร์ (Mr. WONGRAPEE SILIWARIN) | **รหัสนักศึกษา:** 056860405034-0
- **สาขาวิชา / คณะ:** สาขาวิชาวิศวกรรมคอมพิวเตอร์, คณะวิศวกรรมศาสตร์, มหาวิทยาลัยเทคโนโลยีราชมงคลพระนคร (RMUTP)

---

## 1. การเลือกชุดข้อมูลและแหล่งที่มา (Dataset Selection & Data Source)

### 1.1 ข้อมูลทั่วไปของชุดข้อมูล
| รายการ | รายละเอียด |
|---|---|
| **ชื่อชุดข้อมูล (Dataset Name)** | Steam Games Dataset (`FronkonGames/steam-games-dataset`) |
| **เจ้าของ / ผู้รวบรวมข้อมูล (Owner)** | Martin Bustos (FronkonGames) |
| **แหล่งที่มาหลัก (Primary Sources)** | Hugging Face: https://huggingface.co/datasets/FronkonGames/steam-games-dataset <br> Kaggle: https://www.kaggle.com/datasets/fronkongames/steam-games-dataset |
| **เครื่องมือและวิธีการรวบรวมข้อมูล (Collection Method)** | เก็บรวบรวมข้อมูลอัตโนมัติจาก **Steam Web API** และ **SteamSpy API** ผ่านสคริปต์โอเพนซอร์ส (`FronkonGames/Steam-Games-Scraper`) โดยคัดกรองเฉพาะตัวเกมหลักที่เผยแพร่บนแพลตฟอร์ม Steam (ไม่รวม DLC แยก, วิดีโอ หรือ Soundtrack) |
| **ขนาดและขอบเขตข้อมูลดิบ** | ครอบคลุมเกมบน Steam มากกว่า 85,000–120,000+ รายการ ประกอบด้วย ~39–42 คุณลักษณะ เช่น ข้อมูลเปิดตัว ราคา แนวเกม ฟีเจอร์แพลตฟอร์ม ภาษาที่รองรับ รีวิวเชิงบวก/เชิงลบ ยอดผู้ครอบครองประเมิน และเวลาเล่นเฉลี่ย |
| **สัญญาอนุญาต (License)** | Open Dataset สำหรับการศึกษาและวิจัย (เผยแพร่สาธารณะบน Hugging Face / Kaggle) |
| **ไฟล์ข้อมูลที่ผ่านการเตรียมแล้ว** | `data/steam_games_cleaned.csv` (สร้างจากขั้นตอนที่ 2.2 ใน Google Colab Notebook) |

### 1.2 พจนานุกรมข้อมูลจำแนกตาม 4 ชนิดข้อมูลเชิงตาราง (Data Dictionary by Tabular Data Types — บทเรียนที่ 2.2)
| คอลัมน์ (หลังจัดมาตรฐาน) | ชนิดข้อมูลเชิงตาราง (Chapter 2.2) | คำอธิบาย | บทบาทในการวิเคราะห์ |
|---|---|---|---|
| `app_id` | Numerical (Discrete ID) | รหัสอ้างอิงเฉพาะของเกมบน Steam | Key สำหรับตรวจสอบข้อมูลซ้ำ |
| `name`, `genres_clean` | **Text Data** | ชื่อเกมและรายการแนวเกม | ใช้อ้างอิง ค้นหา และสร้าง Feature |
| `release_date` / `release_year`, `release_month` | **Date/Time Data** | วันที่ ปี และเดือนที่วางจำหน่าย | วิเคราะห์แนวโน้มตามเวลา (Trend Charts) & Feature |
| `price`, `positive_rate`, `mid_owners`, `median_playtime_forever` | **Numerical Data (Continuous)** | ราคาขาย (USD), สัดส่วนรีวิวบวก, ยอดผู้เล่นประเมิน, เวลาเล่นมัธยฐาน | วิเคราะห์การกระจาย (Histogram/Box Plot), ความสัมพันธ์ & Feature |
| `required_age`, `dlc_count`, `achievements`, `num_languages`, `num_platforms`, `positive`, `negative` | **Numerical Data (Discrete)** | จำนวน DLC, Achievements, ภาษา, แพลตฟอร์ม และจำนวนรีวิว | วิเคราะห์เชิงปริมาณ & Feature |
| `price_tier`, `primary_genre`, `is_free`, `has_workshop`, `has_steam_cloud`, `has_controller`, `is_coop`, `has_thai_support`, `genre_*` | **Categorical Data** | ช่วงราคา, แนวเกมหลัก, และตัวแปรสถานะฟีเจอร์ (0/1) | เปรียบเทียบกลุ่ม (Comparison/Composition Charts) & Features |
| **`is_very_positive`** *(Target)* | **Categorical (Binary: 0/1)** | **1 = Very Positive (`positive_rate >= 0.80`)**, **0 = ต่ำกว่า 80%** (คัดเฉพาะเกมที่มีรีวิวรวม ≥ 50 รีวิว) | **ตัวแปรเป้าหมายสำหรับ Classification Model** |

---

## 2. กลุ่มผู้ใช้งานเป้าหมายและผู้มีส่วนได้ส่วนเสีย (Target Users & Stakeholders)

1. **นักพัฒนาเกมอิสระ (Indie Game Developers & Small Studios)**
   - **ปัญหาที่เผชิญ:** ตลาด Steam มีเกมเปิดตัวใหม่มากกว่าหมื่นเกมต่อปี นักพัฒนาขนาดเล็กมีงบและเวลาจำกัด จำเป็นต้องตัดสินใจอย่างมีข้อมูลว่าควรพัฒนาเกมแนวใด ตั้งราคาเท่าไร และควรลงทุนเพิ่มฟีเจอร์ใด (เช่น Co-op, Controller Support, Workshop, หรือการแปลหลายภาษา)
   - **ประโยชน์ที่ได้รับ:** ใช้ผลวิเคราะห์และ AI Success Predictor บนแดชบอร์ดเพื่อประเมินแนวโน้มความพึงพอใจของเกมก่อนวางจำหน่ายและวางแผนกลยุทธ์ผลิตภัณฑ์

2. **ผู้จัดจำหน่ายเกมและทีมการตลาด (Game Publishers & Marketing Analysts)**
   - **ปัญหาที่เผชิญ:** ต้องคัดเลือกเกมจากผู้พัฒนาจำนวนมากเพื่อลงทุนสนับสนุน (Publishing Deal) และจัดสรรงบการตลาด/แปลภาษา (Localization Budget) ให้คุ้มค่าที่สุด
   - **ประโยชน์ที่ได้รับ:** ใช้ Genre Opportunity Matrix และ KPI บนแดชบอร์ดเพื่อค้นหากลุ่มตลาดที่มีโอกาสเติบโตสูง (High Satisfaction / Moderate Competition) และใช้โมเดลจำแนกช่วยคัดกรองศักยภาพเบื้องต้น

3. **ผู้ประกอบการและนักวิเคราะห์อุตสาหกรรมเกม (Gaming Industry Analysts)**
   - **ประโยชน์ที่ได้รับ:** ใช้ติดตามภาพรวมการเติบโตของตลาดเกมพีซี การเปลี่ยนแปลงของโมเดลราคา (Free-to-Play vs Premium) และพฤติกรรมการเล่นเกม

---

## 3. วัตถุประสงค์และประโยชน์ที่คาดว่าจะได้รับ (Objectives & Expected Benefits)

### วัตถุประสงค์ของโครงงาน (Project Objectives)
1. **รวบรวมและเตรียมข้อมูลเกมบนแพลตฟอร์ม Steam** ตามกระบวนการ EDA 7 ขั้นตอน และกลุ่มฟังก์ชัน Pandas 8 กลุ่ม ให้ข้อมูลสะอาด ปราศจากข้อมูลซ้ำซ้อนและ Outliers ผิดปกติ พร้อมสร้าง 39 Features ที่ปราศจาก Data Leakage
2. **วิเคราะห์และนำเสนอข้อมูลด้วยภาพ (Data Visualization) พร้อมการเล่าเรื่องด้วยข้อมูล (Data Storytelling)** ภายใต้กรอบ **`DATA → INFORMATION → INSIGHT → DECISION`** โดยเลือกใช้แผนภูมิให้ครบทุกวัตถุประสงค์ (Comparison, Trend, Composition, Distribution, Relationship, Performance Evaluation)
3. **พัฒนาและประเมินประสิทธิภาพแบบจำลองการจำแนกข้อมูล (Classification Model)** เปรียบเทียบ 4 อัลกอริทึม (Logistic Regression, Random Forest, XGBoost, LightGBM) และประเมินผลด้วย Confusion Matrix, ROC Curve และ Precision–Recall Curve
4. **พัฒนาแดชบอร์ดเชิงโต้ตอบ (Interactive Dashboard)** ด้วย Streamlit และ Plotly เพื่อให้ผู้ใช้งานกรองสำรวจข้อมูล ดาวน์โหลด CSV และจำลองทำนายโอกาสความสำเร็จของเกมใหม่ได้แบบเรียลไทม์

---

## 4. ความสอดคล้องกับแนวคิดและทฤษฎีที่ศึกษาในรายวิชา (Course Theory Alignment)

โครงงานนี้ประยุกต์ใช้แนวคิดและเครื่องมือจากบทเรียนทั้ง 4 สัปดาห์อย่างเป็นระบบ:

| บทเรียนในรายวิชา | แนวคิดและทฤษฎีที่ประยุกต์ใช้ในโครงงาน | ตำแหน่งที่ปรากฏในโครงงาน |
|---|---|---|
| **บทที่ 1.1: Principles of Data Visualization** | กรอบ `DATA → INFORMATION → INSIGHT → DECISION`, ประเภทการนำเสนอแบบ Interactive Graphic & Dashboard, กลุ่มแผนภูมิครบทั้ง Comparison / Trend / Composition / Distribution / Relationship / Performance Evaluation (Confusion Matrix, ROC, Precision–Recall), และ 6 Elements of Data Visualization | Notebook หัวข้อ 2.3–2.5 และ Dashboard (`app.py`) |
| **บทที่ 2.1–2.2: Data Preparation with NumPy & Pandas** | กระบวนการ **EDA 7 ขั้นตอน** (`info()`, `head()`, `describe()`, `isnull().sum()`, Outliers, `corr()`, Visualization, Insight), การจำแนก **4 ชนิดข้อมูลเชิงตาราง** และ **8 กลุ่มฟังก์ชัน Pandas** (รวม `groupby` และ `pivot_table`) | Notebook หัวข้อ 2.2 และเอกสารนี้ (หัวข้อ 1.2) |
| **บทที่ 3.1: Data Visualization with Python** | **Anatomy of a Figure 13 องค์ประกอบ** (Title, Spines, Ticks, Gridlines, Legend, Marker, Custom `hovertemplate`, `add_annotation`), การกำหนด **Custom Color Theme (`rcParams`)** ตามทฤษฎีสี (Sequential / Diverging / Highlight / Alert), **Font & Typography**, และการใช้ไลบรารีครบทั้ง 4 ตัว (**Pandas `.plot()`, Matplotlib, Seaborn, Plotly**) | Notebook หัวข้อ 2.3 และ Dashboard (`app.py`) |
| **บทที่ 3.2: Gold Project Methodology** | สถาปัตยกรรมครบวงจร 5 ขั้นตอน (Data Collection → Data Preparation → Visualization & Storytelling → ML Model & Evaluation → Interactive Streamlit Dashboard พร้อมฟิลเตอร์ Sidebar และปุ่ม Export CSV) | ทั้งโปรเจกต์ (`Notebook` → `Dashboard`) |
