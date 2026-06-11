import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['Species'] = iris.target
print("Summary Statistics:")
print(df.describe())
sns.histplot(df['sepal length (cm)'])
plt.savefig("distribution.png")
plt.show()
plt.figure(figsize=(8,6))
sns.heatmap(df.iloc[:,0:4].corr(), annot=True, cmap='coolwarm')
plt.savefig("heatmap.png")
plt.show()
sns.pairplot(df, hue='Species')
plt.savefig("pairplot.png")
plt.show()
print("EDA completed successfully!")