# Task 1: Load and Explore the Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: Dataset not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# Display first few rows
print("\nFirst five rows of dataset:")
display(df.head())

# Check structure
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# No missing values in Iris dataset, but if there were:
# df = df.dropna()  # or df.fillna(method="ffill")


# Task 2: Basic Data Analysis

# Basic statistics
print("\nDescriptive statistics:")
display(df.describe())

# Grouping: Average of numerical columns per species
group_means = df.groupby("target").mean()
print("\nAverage values by species (encoded as target):")
display(group_means)

# Map target back to species names
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("\nAverage values by species (with names):")
display(df.groupby("species").mean())

# Task 3: Data Visualization

# Line chart – pretend sepal length is over "index" like time
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Sepal Length Trend over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar chart – average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram – distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter plot – Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()