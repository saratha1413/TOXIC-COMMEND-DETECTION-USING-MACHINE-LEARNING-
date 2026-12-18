          TOXIC COMMENT DETECTION USING
                    MACHINE  LEARNING

IMPLEMENT IN MACHINE LEARNING MODEL(Model.py):
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Sample dataset
data = {
    "comment": [
        "I hate you",
        "You are stupid",
        "This is awesome",
        "Great work",
        "You idiot",
        "Nice post",
        "Shut up",
        "Wonderful content"
    ],
    "label": [1,1,0,0,1,0,1,0]
}

df = pd.DataFrame(data)

# Text vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["comment"])

y = df["label"]

# Model training
model = LogisticRegression()
model.fit(X,y)

# Save model
pickle.dump(model, open("toxic_model.pkl","wb"))
pickle.dump(vectorizer, open("vectorizer.pkl","wb"))

print("Model trained and saved")

FLASK WEB APPLICATION CODE(App.py):
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("toxic_model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    comment = request.form.get('comment', '')

    vector = vectorizer.transform([comment])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        result = "Toxic Comment"
    else:
        result = "Non Toxic Comment"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)







FRONTEND(Index.html):

<!DOCTYPE html>
<html>
<head>
<title>Toxic Comment Detector</title>
<style>

body{
font-family: Arial;
background:#f2f2f2;
text-align:center;
padding-top:100px;
}

.container{
background:white;
width:400px;
margin:auto;
padding:30px;
border-radius:10px;
box-shadow:0 0 10px gray;
}

textarea{
width:90%;
height:100px;
}

button{
padding:10px 20px;
background:blue;
color:white;
border:none;
}

</style>
</head>

<body>

<div class="container">

<h2>AI Toxic Comment Detector</h2>

<form action="/predict" method="post">

<textarea name="comment" placeholder="Enter comment"></textarea>

<br><br>

<button type="submit">Check Comment</button>

</form>

<br>

<h3>{{ prediction_text }}</h3>

</div>

</body>
</html>


REQUIRED LIBRARIES:

pip install flask
pip install pandas
pip install scikit-learn





 
 

 









 












  

