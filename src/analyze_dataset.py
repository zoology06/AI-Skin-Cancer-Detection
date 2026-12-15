
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load metadata
df = pd.read_csv("data/raw/HAM10000_metadata.csv")

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Disease distribution
disease_counts = df["dx"].value_counts()

print("HAM10000 Dataset Analysis")
print("=========================")
print("Total Images:", len(df))
print("\nDisease Distribution:")
print(disease_counts)

# Plot disease distribution
plt.figure(figsize=(10, 6))
disease_counts.plot(kind="bar")

plt.title("HAM10000 Disease Distribution")
plt.xlabel("Disease Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/disease_distribution.png")
plt.show()
