# 🎓 EduPredict AI — Student Performance Analytics

A Machine Learning powered web application built with **Streamlit**, **Scikit-Learn**, and **Seaborn** that predicts student performance scores based on study habits, sleep schedules, attendance, tutoring sessions, and stress levels.

![EduPredict AI Banner](bg_img.jfif)

---

## 🌟 Key Features

- **🎯 Real-Time Score Predictor**: Input student parameters to predict performance score (%), academic grade (A-F), class percentile, and actionable study recommendations.
- **📊 Seaborn Data Analytics**: Exploratory data analysis visualizing parameter correlations, sleep category impact, study hours regression, and stress trends.
- **📋 Interactive 200-Student Dataset**: Explore the synthesized training dataset and view statistical summary metrics.
- **⚙️ Machine Learning Pipeline**: Random Forest Regressor trained on synthesized student data ($R^2 > 93\%$).
- **🎨 Video & Retro Typography**: Full-screen video background (`bg_video.mp4`), glassmorphism UI containers, and custom Pixelify Sans & Gotu typography.

---

## 🛠️ Project Structure

```
Stud_Predict/
├── app.py              # Main Streamlit web application
├── model.py            # Synthetic dataset generator & Random Forest ML pipeline
├── analytics.py        # Seaborn data visualization functions
├── bg_video.mp4        # Full-screen background video
├── bg_img.jfif         # Fallback pixel-art background image
├── but_bg.jpg          # Predict button background image
├── .streamlit/
│   └── config.toml     # Streamlit theme configuration
├── requirements.txt    # Python package dependencies
└── README.md           # Project documentation
```

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Web Application
```bash
py -m streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## ⚙️ Machine Learning Model

- **Algorithm**: `RandomForestRegressor` (100 estimators)
- **Features Evaluated**:
  - `Hours Studied` (Weekly)
  - `Sleep Hours` (Nightly)
  - `Extracurricular Hours` (Weekly)
  - `Previous Score (%)`
  - `Attendance Rate (%)`
  - `Tutoring Sessions` (Monthly)
  - `Stress Level` (1-10)
- **Target Variable**: `Performance Score` (0-100%)
- **Accuracy Metric**: $R^2 \approx 0.934$
