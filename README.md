# ML Classification Project

## Overview
This project implements a Machine Learning model to perform classification on a consumer dataset to explore the shopping behaviour trends.  
The model is trained using Scikit-learn and deployed using Streamlit to provide an interactive prediction interface.

## Project Structure
project-name/
│
├── data/
│ └── dataset.csv
│
├── model/
│ └── model.pkl
│
├── ml/
│ └── predict.py
│ └── train_model.py
│
├── main.py
├── requirements.txt
└── README.md

## Dataset
The dataset contains features used to train the regression model.  
Key steps performed during preprocessing include:

- Handling missing values
- Feature scaling
- Train-test split

## Model
The model was built using **Scikit-learn** and trained using the following steps:

1. Data preprocessing
2. Feature engineering
3. Model training
4. Model evaluation
5. Model serialization using pickle

Example algorithm used:
- Linear Regression / XGBRegressor

## Installation

Clone the repository:

```bash
git clone https://github.com/anjalimavingal/HousePrices.git
cd HousePrices
```
Create virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

**Running the Application**

Run the Streamlit application:

streamlit run app.py

The application will open in your browser at:

http://localhost:8501

Example Prediction Workflow:

1.Enter input feature values in the UI
2.Click the Predict button
3.The model returns the predicted class

**Requirements**

Main dependencies used:

Python
pandas
numpy
scikit-learn
seaborn
streamlit
fastapi
uvicorn
joblib

Install them using:

pip install -r requirements.txt

Future Improvements:

1.Add model explainability (SHAP / feature importance)
2.Improve UI for better user experience
3.Deploy using Docker

Author

Your Name
GitHub: https://github.com/anjalimavingal
