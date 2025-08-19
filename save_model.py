import pandas as pd
import ast
import pickle
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("tmdb_5000_movies.csv")

# Extract first genre from the list
df['genres'] = df['genres'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)])
df['genres'] = df['genres'].apply(lambda x: x[0] if x else 'Unknown')

# Convert release_date to release year
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['release_year'] = df['release_date'].dt.year

# Use only selected columns
df = df[['budget', 'popularity', 'runtime', 'genres', 'release_year', 'vote_average']]
df.dropna(inplace=True)

# One-hot encode genres
df = pd.get_dummies(df, columns=['genres'])

# Split into features and label
X = df.drop('vote_average', axis=1)
y = df['vote_average']

# Train the model
model = RandomForestRegressor()
model.fit(X, y)

# Save the list of feature names in order
with open('model_features.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)



print("✅ Model saved as features.pkl")
