from flask import Flask, render_template, request
from pyspark.sql import SparkSession
from pyspark.ml.clustering import KMeansModel
from pyspark.sql import Row

app= Flask(__name__)
spark = SparkSession.builder.appName("CustomerSegmentationWeb").getOrCreate()
model = KMeansModel.load("customer_segmentation_model")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict',methods= ['POST'])
def predict():
    data = request.form.to_dict()
    age = int(data["age"])
    income = float(data["income"])
    score = float(data["score"])
    gender = 1.0 if data['gender'].lower() == 'male' else 0.0

    input_row = Row(Gender_index=gender, Age = age, Income = income, Score = score)
    df = spark.createDataFrame([input_row])
    df = df.withColumnRenamed("Income", "Annual Income (k$)") \
       .withColumnRenamed("Score", "Spending Score (1-100)")


    from pyspark.ml.feature import VectorAssembler

    assembler = VectorAssembler(inputCols=["Gender_index", "Age", "Annual Income (k$)", "Spending Score (1-100)"],
                             outputCol="features")

    df = assembler.transform(df)

    prediction = model.transform(df)
    segment = int(prediction.select("segment").first()["segment"])

    return render_template('index.html', prediction_text=f"Customer belongs to Segment #{segment}")

if __name__ == '__main__':
    app.run(debug=True,port=5001 )             