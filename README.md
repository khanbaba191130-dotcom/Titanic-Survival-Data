# 🚢 Titanic Survival Dashboard

**Course:** Exploratory Data Analysis  
**Instructor:** Ali Hassan Sherazi  
**Framework:** Streamlit  

---

## 📁 Project Structure

```
dashboard_project/
├── data/
│   └── tested.csv          ← Place your EXACT dataset file here
├── notebooks/
│   └── analysis.ipynb      ← EDA notebook (optional)
├── app.py                  ← Main Streamlit dashboard
├── charts.py               ← All 10 chart functions
├── filters.py              ← Data loading, cleaning & filter logic
├── requirements.txt        ← Python dependencies
└── README.md               ← This file
```

---

## ⚙️ Installation & Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place the dataset

Copy your CSV file into the `data/` folder.  
**Do NOT rename the file** — the app reads `data/tested.csv`.

### 3. Run the dashboard

```bash
streamlit run app.py
```

The dashboard will open automatically at `http://localhost:8501`.

---

## 📊 Charts Included

| # | Chart Type | Insight |
|---|-----------|---------|
| 1 | Pie Chart | Overall survival proportion |
| 2 | Histogram | Age distribution by survival |
| 3 | Line Chart | Survival rate across age groups |
| 4 | Bar Chart | Survival rate by passenger class |
| 5 | Scatter Plot | Age vs Fare relationship |
| 6 | Box Plot | Fare spread per passenger class |
| 7 | Heatmap | Feature correlation matrix |
| 8 | Area Chart | Cumulative survivor count over age |
| 9 | Count Plot | Passenger count by sex |
| 10 | Violin Plot | Age distribution by class & survival |

---

## 🔍 Filters Available

- **Search** — keyword search across all columns  
- **Sex** — multi-select filter  
- **Passenger Class** — multi-select filter  
- **Port of Embarkation** — multi-select filter  
- **Age Range** — numeric slider  
- **Fare Range** — numeric slider  
- **Reset** — clears all filters back to defaults  

All filters are **linked** — every chart updates simultaneously.

---

## 💡 Key Insights

- **Overall survival rate is ~38%** — the majority did not survive.  
- **1st class passengers** had the highest survival rate (~63%), 3rd class the lowest (~24%).  
- **Women survived at a far higher rate** than men, consistent with "women and children first."  
- **Children under 10** had a higher survival probability than teenagers or adults.  
- **Fare and survival are positively correlated** — higher fare passengers (1st class) were more likely to survive.  
- **Age and fare show weak direct correlation** (~0.09), but class mediates both.

---

## 📦 Dependencies

- Python 3.x  
- pandas, numpy  
- matplotlib, seaborn  
- streamlit  
