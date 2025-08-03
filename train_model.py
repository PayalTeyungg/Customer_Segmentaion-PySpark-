#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os

os.chdir('/Users/payalteyung/Desktop/DA/Customer Segmentation')
print(os.getcwd())


# In[3]:


get_ipython().system('pip install pyspark')


# In[4]:


from pyspark.sql import SparkSession


# In[6]:


from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.clustering import KMeans
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[7]:


#start spark session
spark = SparkSession.builder.appName("CustomerSegmentation").getOrCreate()


# In[8]:


#load data
df = spark.read.csv("Mall_customers.csv", header = True, inferSchema=True)
df.printSchema()
df.show()


# In[9]:


df = df.drop("CustomerID")


# In[11]:


df.head(5)


# In[12]:


#convert to pandas for EDA
df_pd = df.toPandas()


# In[13]:


print(df_pd.describe())


# In[15]:


plt.figure(figsize=(8,4))
sns.histplot(df_pd['Age'],kde=True)
plt.title("Age Distribution")
plt.show()


# In[17]:


plt.figure(figsize=(8,4))
sns.histplot(df_pd["Annual Income (k$)"],kde = True)
plt.title("Income Distribution")
plt.show()


# This visualization suggests that the dataset contains a majority of middle-income individuals, with a gradual decrease in population as income increases.

# In[19]:


plt.figure(figsize=(8,4))
sns.boxplot(x = 'Gender', y = 'Spending Score (1-100)', data= df_pd)
plt.title("Spending Score by Gender")
plt.show()


# Both genders have similar spending behaviors on average, with comparable medians and ranges.
# 
# However, males might show slightly more variation (wider IQR), meaning male spending scores fluctuate a bit more within the middle range.
# 
# This distribution is fairly balanced between the genders.

# In[21]:


plt.figure(figsize=(8, 6))
numeric_df = df_pd.select_dtypes(include='number')
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# Feature Engineering

# In[22]:


gender_indexer = StringIndexer(inputCol='Gender', outputCol='Gender_index')
df = gender_indexer.fit(df).transform(df)


# In[23]:


assembler = VectorAssembler(
    inputCols=["Gender_index","Age","Annual Income (k$)","Spending Score (1-100)"],
    outputCol="features"
)
df = assembler.transform(df)


# In[24]:


#KMeans Clustering
kmeans = KMeans(k=5, seed=1, featuresCol='features', predictionCol='segment')
model = kmeans.fit(df)
predictions= model.transform(df)


# In[25]:


#visualization of segments
predictions_pd = predictions.select("Age","Annual Income (k$)","Spending Score (1-100)","segment").toPandas()


# In[27]:


plt.figure(figsize=(10,6))
sns.scatterplot(
    x="Annual Income (k$)", 
    y="Spending Score (1-100)", 
    hue="segment", 
    palette="Set2", 
    data=predictions_pd
)
plt.title("Customer Segments")
plt.show()


# In[28]:


#save model
model.write().overwrite().save("customer_segmentation_model")


# In[29]:


spark.stop()


# In[ ]:




