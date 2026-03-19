import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBRegressor
import joblib

df = pd.read_csv("data/boston.csv")

df['PRICE'] = df['MEDV']
df.drop(columns='MEDV', inplace=True)
# print(df.head())
# print(df.describe())
# print(df.isnull().any())
# print(df.duplicated().sum())

target = df.columns[-1]
# print(f"\nClass distribution:")
unique , counts = np.unique(df[target],return_counts=True)
# print("Unique", unique)
# print("Count",counts)

# plt.figure(figsize=(8,5))
# plt.bar(unique, counts)
# plt.xlabel("Classes of Target")
# plt.ylabel("Count")
# plt.title("Class Distribution")
# plt.show()

# corr = df.corr()
# print(corr)

#EDA

# plt.figure(figsize=(16,10))
# sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=True)
# plt.title("Correlation Matrix")
# plt.show()

def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print (f"\nModel: {name}")
    print ('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))
    print ('Mean Squared Error:' , metrics.mean_squared_error(y_test, y_pred))
    print ('Root Mean Squared Error:' , np.sqrt(metrics.mean_squared_error(y_test, y_pred)))  
    print ("R2 Score:", metrics.r2_score(y_test, y_pred))  
    
    plt.figure(figsize=(7,5))

    plt.scatter(y_test, y_pred, c='red')

    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted House Prices")

    plt.show()

    residuals = y_test - y_pred

    plt.figure(figsize=(7,5))
    plt.scatter(y_pred, residuals)


    plt.axhline(y=0)

    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")

    plt.show()
    
    sns.histplot(residuals, kde=True)

    plt.title("Residual Distribution")
    plt.show()


#feature engineering setup
X=df.drop(columns='PRICE')
y=df['PRICE']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

xgb_model=XGBRegressor()
xgb_model.fit(X_train,y_train)
evaluate_model(xgb_model, X_test, y_test, "XGB Regressor" )

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
evaluate_model(lin_model, X_test, y_test, "Linear Regression" )

joblib.dump(xgb_model, "model.pkl")



