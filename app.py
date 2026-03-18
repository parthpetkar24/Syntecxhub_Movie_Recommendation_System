from flask import Flask
from flask import request
from flask import jsonify
import pickle
import pandas as pd

app = Flask(__name__)

movies = pickle.load(open("model/movies.pkl","rb"))
similarity = pickle.load(open("model/similarity.pkl","rb"))

def recommend(movie):
    idx = movies[movies["title"]==movie].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(
        scores,
        key=lambda x:x[1],
        reverse=True
    )
    scores = scores[1:6]
    movie_indices = [i[0] for i in scores]
    return list(
        movies["title"].iloc[movie_indices]
    )

@app.route("/recommend")
def get_recommendation():
    movie = request.args.get("movie")
    result = recommend(movie)
    return jsonify(result)

if __name__=="__main__":
    app.run(debug=True)