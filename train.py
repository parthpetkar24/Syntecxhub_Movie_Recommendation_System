import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

movies = pd.read_csv("Movie_Recommender_Dataset/movies.csv")
ratings = pd.read_csv("Movie_Recommender_Dataset/ratings.csv")
tags = pd.read_csv("Movie_Recommender_Dataset/tags.csv")
print(movies.head())

movies.info()
ratings.info()
movies.isnull().sum()
ratings.isnull().sum()

movies.shape
ratings["rating"].describe()
ratings.groupby("movieId")["rating"].count().sort_values(ascending=False).head(10)
movies["genres"].value_counts().head(10)

movies = movies[movies['genres'] != '(no genres listed)']
movie_data = movies.merge(ratings,on="movieId")

movie_stats = movie_data.groupby("title").agg({
    "rating":"mean",
    "userId":"count"
}).reset_index()

movie_stats.columns=["title","avg_rating","rating_count"]

movie_stats = movie_stats[movie_stats["rating_count"]>50]

tags_grouped = tags.groupby("movieId")["tag"].apply(
    lambda x:" ".join(x.astype(str))
).reset_index()
movies = movies.merge(tags_grouped,on="movieId",how="left")
movies["tag"] = movies["tag"].fillna("")

movies["content"] = movies["genres"] + " " + movies["tag"]

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies["content"])

similarity = cosine_similarity(tfidf_matrix)

def recommend(movie):
    idx = movies[movies["title"]==movie].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x:x[1], reverse=True)
    scores = scores[1:6]
    movie_indices = [i[0] for i in scores]
    return movies["title"].iloc[movie_indices]

pickle.dump(movies,open("model/movies.pkl","wb"))
pickle.dump(similarity,open("model/similarity.pkl","wb"))