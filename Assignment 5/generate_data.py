import pandas as pd
import numpy as np

np.random.seed(42)

n_samples = 1000
age = np.random.randint(18, 80, n_samples)
bmi = np.random.normal(25, 5, n_samples)
blood_pressure = np.random.normal(120, 15, n_samples)
cholesterol = np.random.normal(200, 30, n_samples)
glucose = np.random.normal(100, 20, n_samples)

# Simple rule to create a binary disease target
# Higher values increase probability of disease (1)
risk_score = (age/80) + (bmi/40) + (blood_pressure/150) + (cholesterol/250) + (glucose/150)
target = (risk_score > np.median(risk_score)).astype(int)

df = pd.DataFrame({
    'age': age,
    'bmi': bmi,
    'blood_pressure': blood_pressure,
    'cholesterol': cholesterol,
    'glucose': glucose,
    'target_disease': target
})

df.to_csv('dummy_dataset.csv', index=False)
print("dummy_dataset.csv generated!")
