import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("mobiles_dataset_2025.csv")

# --- CLEANING ---
df['RAM'] = df['RAM'].str.extract(r'(\d+)').astype(float)
df['Battery Capacity'] = df['Battery Capacity'].str.extract(r'(\d+)').astype(float)

df['Launched Price (India)'] = df['Launched Price (India)']\
    .str.replace('₹', '', regex=False)\
    .str.replace('INR', '', regex=False)\
    .str.replace(',', '', regex=False)\
    .str.strip()

df['Launched Price (India)'] = pd.to_numeric(df['Launched Price (India)'], errors='coerce')
df = df.dropna()

# --- ENCODE COMPANY NAME ---
df['Company Name'] = df['Company Name'].astype('category')
df['company_encoded'] = df['Company Name'].cat.codes

# Target
df['price_drop'] = (df['Launched Price (India)'] < df['Launched Price (India)'].median()).astype(int)

# Features
X = df[['RAM', 'Battery Capacity', 'company_encoded']]
y = df['price_drop']

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# --- UI ---
st.title("📱 Phone Price Predictor")

ram = st.number_input("RAM (GB)", min_value=1.0)
battery = st.number_input("Battery Capacity (mAh)", min_value=1000.0)

# Dropdown for company
company_list = df['Company Name'].unique()
company = st.selectbox("Select Company", company_list)

# Convert selected company to encoded value
company_code = df[df['Company Name'] == company]['company_encoded'].values[0]

if st.button("Predict"):
    result = model.predict([[ram, battery, company_code]])
    
    if result[0] == 1:
        st.success("📉 Price likely LOW")
    else:
        st.error("📈 Price likely HIGH")