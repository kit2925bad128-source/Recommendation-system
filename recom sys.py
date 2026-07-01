import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


movies = {
    "Movie": [
        "Avengers Endgame",
        "Iron Man",
        "Captain America",
        "Spider-Man",
        "Doctor Strange",
        "Thor Ragnarok",
        "Batman",
        "The Dark Knight",
        "Joker",
        "Interstellar",
        "Inception",
        "The Matrix",
        "John Wick",
        "Mission Impossible",
        "Fast and Furious"
    ],

    "Genre": [
        "Action Superhero Adventure",
        "Action Superhero Sci-Fi",
        "Action Superhero Adventure",
        "Action Superhero Comedy",
        "Fantasy Magic Adventure",
        "Action Comedy Fantasy",
        "Action DC Crime",
        "Action DC Crime",
        "Drama Crime Thriller",
        "Sci-Fi Space Adventure",
        "Sci-Fi Mind Thriller",
        "Sci-Fi Action",
        "Action Crime",
        "Action Spy Thriller",
        "Action Racing"
    ]
}

df = pd.DataFrame(movies)


vectorizer = CountVectorizer()

matrix = vectorizer.fit_transform(df["Genre"])


similarity = cosine_similarity(matrix)


def recommend(movie_name):

    if movie_name not in df["Movie"].values:
        print("\nMovie not found.")
        return

    index = df[df["Movie"] == movie_name].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    count = 0

    for i in scores[1:]:

        print(df.iloc[i[0]]["Movie"])

        count += 1

        if count == 5:
            break


print("=" * 50)
print("      MOVIE RECOMMENDATION SYSTEM")
print("=" * 50)

print("\nAvailable Movies:\n")
for movie in df["Movie"]:
    print("-", movie)

while True:
    movie = input("\nEnter Movie Name (or type 'exit' to quit): ").strip()

    if movie.lower() == "exit":
        print("\nThank you for using the Movie Recommendation System!")
        break

    recommend(movie)

    choice = input("\nDo you want to search another movie? (yes/no): ").strip().lower()

    if choice != "yes":
        print("\nThank you for using the Movie Recommendation System!")
        break
