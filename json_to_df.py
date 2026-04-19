import json
import pandas as pd

with open('training_examples.json', 'r') as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Keep only text and label, drop everything else
df = df[['text', 'label']].copy()

# Map string labels to numbers if needed
label_map = {'ham': 0, 'phishing': 1, 'spam': 2}
df['label'] = df['label'].map(label_map)

# Drop any rows with missing text or label
df = df.dropna()

print(df['label'].value_counts())
print(f"Total samples: {len(df)}")

df.to_csv('phishing_data.csv', index=False)