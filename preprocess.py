import pandas as pd
import pickle

# Load the expected column order
with open('model_features.pkl', 'rb') as f:
    expected_columns = pickle.load(f)

def preprocess_input(budget, popularity, runtime, release_year, genre):
    data = {
        'budget': [budget],
        'popularity': [popularity],
        'runtime': [runtime],
        'release_year': [release_year],
        'genre': [genre]
    }
    df = pd.DataFrame(data)

    # One-hot encode genre
    genre_dummies = pd.get_dummies(df['genre'], prefix='genres')
    df = df.drop('genre', axis=1)
    df = pd.concat([df, genre_dummies], axis=1)

    # Add any missing columns
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    # Final column order
    df = df[expected_columns]

    return df
