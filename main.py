import pandas as pd

df = pd.read_csv("mobiles_dataset_2025.csv")

# Fix RAM
df['RAM'] = df['RAM'].str.extract(r'(\d+)').astype(float)

# Fix Battery
df['Battery Capacity'] = df['Battery Capacity'].str.extract(r'(\d+)').astype(float)

# Fix Screen Size
df['Screen Size'] = df['Screen Size'].str.extract(r'(\d+\.?\d*)').astype(float)

# Fix Price (handles ₹, INR, commas)
df['Launched Price (India)'] = df['Launched Price (India)']\
    .str.replace('₹', '', regex=False)\
    .str.replace('INR', '', regex=False)\
    .str.replace(',', '', regex=False)\
    .str.strip()

df['Launched Price (India)'] = pd.to_numeric(df['Launched Price (India)'], errors='coerce')

# Drop rows where conversion failed
df = df.dropna()

print(df.head())


print(df[['RAM','Battery Capacity','Screen Size','Launched Price (India)']].head())


df['price_drop'] = (df['Launched Price (India)'] < df['Launched Price (India)'].median()).astype(int)

X = df[['RAM', 'Battery Capacity', 'Screen Size']]
y = df['price_drop']


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

sample = [[8, 5000, 6.5]]  # RAM, Battery, Screen
print("Prediction:", model.predict(sample))