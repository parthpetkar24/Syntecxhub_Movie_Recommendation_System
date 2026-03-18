# Movie Recommendation System

## Overview

This project implements a **content‑based Movie Recommendation System**
using the MovieLens dataset.\
The system uses TF‑IDF vectorization and cosine similarity to recommend
similar movies and exposes recommendations via a simple Flask API.

------------------------------------------------------------------------

## Project Structure

    Syntecxhub_Movie_Recommendation_System/

    │
    ├── app.py
    ├── train.py
    ├── requirements.txt
    ├── README.md
    │
    ├── Movie_Recommender_Dataset/      # (create manually and place dataset here)
    │   ├── links.csv
    │   ├── movies.csv
    │   ├── ratings.csv
    │   ├── README.txt
    │   ├── tags.csv
    │
    ├── model/                          # (CREATE THIS DIRECTORY BEFORE TRAINING)
    │   ├── movies.pkl
    │   ├── similarity.pkl
    │
    └── .gitignore

------------------------------------------------------------------------

## Important Setup Steps

### 1 Create required directories

Before running the project create:

    data/
    model/

Example:

Windows:

    mkdir data
    mkdir model

Linux/Mac:

    mkdir data model

------------------------------------------------------------------------

## 2 Install dependencies

    pip install -r requirements.txt

------------------------------------------------------------------------

## 3 Train model

Run:

    python train.py

This will generate:

    model/movies.pkl
    model/similarity.pkl

------------------------------------------------------------------------

## 4 Run Flask API

    python app.py

Server starts:

    http://127.0.0.1:5000

------------------------------------------------------------------------

## 5 Test recommendation endpoint

Example:

    http://127.0.0.1:5000/recommend?movie=Toy Story (1995)

Example response:

    [
     "Toy Story 2 (1999)",
     "A Bug's Life (1998)",
     "Monsters Inc (2001)"
    ]

------------------------------------------------------------------------

## API Endpoint

### GET /recommend

Parameters:

    movie (string)

Example:

    /recommend?movie=Batman (1989)

Returns:

Top 5 similar movies.

------------------------------------------------------------------------

## Model Details

Algorithm:

Content Based Filtering

Techniques:

TF‑IDF Vectorization\
Cosine Similarity

Pipeline:

Dataset → Cleaning → Feature Engineering → TFIDF → Similarity Matrix →
Recommendations

------------------------------------------------------------------------

## Notes

Model files are not uploaded due to GitHub file size limits.

To regenerate:

    python train.py

------------------------------------------------------------------------

## Future Improvements

Possible upgrades:

Hybrid recommender\
Collaborative filtering\
FastAPI deployment\
Docker container\
Frontend UI\
Recommendation ranking

------------------------------------------------------------------------
