# 🏏 IPL Match Analysis, ML Prediction & Interactive Dashboard

## 📌 Project Overview
An end-to-end data science project analyzing historical IPL match data to uncover strategic insights, predict match outcomes using Machine Learning, and deploy an interactive desktop dashboard. Built to demonstrate data pipeline engineering, exploratory data analysis (EDA), and predictive modeling skills.

## 🛠️ Tech Stack
- **Data Manipulation & Engineering**: Python, Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn (Random Forest Classifier)
- **Application Deployment**: Python Tkinter GUI

## 📊 Key Insights Discovered
1. **Toss Impact**: Winning the toss provides no statistically significant advantage (~50/50 win probability), proving it is largely a game of chance.
2. **Venue Bias**: High-scoring venues like Wankhede Stadium significantly impact first-innings totals, making venue a highly predictive feature for ML models.
3. **Player Efficiency**: Filtering for minimum ball/over thresholds reveals the true "elite" batters and bowlers, separating statistical noise from genuine performance.

## 🤖 Machine Learning Model
- **Objective**: Pre-match winner prediction (Team 1 vs Team 2).
- **Algorithm**: Random Forest Classifier.
- **Key Features**: Historical team win rates, venue match count, toss decision.
- **Constraint**: Strictly avoided data leakage by excluding post-match features (e.g., first-innings score, player of the match).

## 🚀 How to Run
### 1. Clone the Repository
```bash
git clone https://github.com/LavanyaBani/ipl-data-analysis-ml.git
cd ipl-data-analysis-ml
```
### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

###3. Run the Jupyter Notebooks
Open the notebooks in the notebooks/ folder sequentially to view the data pipeline, EDA, and ML modeling.
1_data_cleaning_and_feature_engineering.ipynb
2_eda_and_visualizations.ipynb
3_ml_prediction_model.ipynb

###4. Launch the Interactive Dashboard
Run the standalone Tkinter application to interact with the data:
```bash
python src/app.py
```
📂 Repository Structure
```
ipl-data-analysis-ml/
├── data/
│   ├── raw/                 # Original Kaggle datasets
│   └── processed/           # Cleaned and feature-engineered CSV
├── notebooks/               # Jupyter notebooks for pipeline, EDA, and ML
|── src/
│   └── app.py               # Tkinter GUI Application
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```
Author
[Lavanya Bani]
[Linkedin](https://www.linkedin.com/in/lavanya-bani/) | [Github](https://github.com/LavanyaBani) | [Email: lavanyabani@gmail.com]
