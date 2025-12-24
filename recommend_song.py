import pandas as pd
import random

songs = pd.read_csv("songs.csv")

def recommend_song(emotion):
    filtered = songs[songs['emotion'] == emotion]

    if filtered.empty:
        return "Play something chill 😌"

    return random.choice(filtered['song'].tolist())
