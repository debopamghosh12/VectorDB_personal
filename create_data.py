import pandas as pd

# Amra Genre add korechi
data = {
    "id": range(1, 21),
    "title": [
        "The Matrix", "Inception", "Interstellar", "The Conjuring", "It",
        "Finding Nemo", "Toy Story", "The Lion King", "Avengers: Endgame", "Iron Man",
        "The Notebook", "Titanic", "La La Land", "John Wick", "Die Hard",
        "Silence of the Lambs", "Se7en", "Hangover", "Superbad", "Arrival"
    ],
    "genre": [
        "Sci-Fi", "Sci-Fi", "Sci-Fi", "Horror", "Horror",
        "Animation", "Animation", "Animation", "Action", "Action",
        "Romance", "Romance", "Romance", "Action", "Action",
        "Thriller", "Thriller", "Comedy", "Comedy", "Sci-Fi"
    ],
    "plot": [
        "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.",
        "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
        "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "Paranormal investigators work to help a family terrorized by a dark presence in their farmhouse.",
        "In the summer of 1989, a group of bullied kids band together to destroy a shape-shifting monster, which disguises itself as a clown.",
        "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish sets out on a journey to bring him home.",
        "A cowboy doll is profoundly threatened and jealous when a new spaceman figure supplants him as top toy in a boy's room.",
        "Lion prince Simba and his father are targeted by his bitter uncle, who wants to ascend the throne himself.",
        "After the devastating events of Infinity War, the universe is in ruins. With the help of remaining allies, the Avengers assemble once more.",
        "After being held captive in an Afghan cave, a billionaire engineer creates a unique weaponized suit of armor to fight evil.",
        "A poor yet passionate young man falls in love with a rich young woman, giving her a sense of freedom, but they are soon separated because of their social differences.",
        "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.",
        "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future.",
        "An ex-hitman comes out of retirement to track down the gangsters that killed his dog and took everything from him.",
        "An NYPD officer tries to save his wife and several others taken hostage by German terrorists during a Christmas party at the Nakatomi Plaza.",
        "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer.",
        "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.",
        "Three buddies wake up from a bachelor party in Las Vegas, with no memory of the previous night and the bachelor missing.",
        "Two co-dependent high school seniors are forced to deal with separation anxiety after their plan to stage a booze-soaked party goes awry.",
        "A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world."
    ]
}

df = pd.DataFrame(data)
df.to_csv("movies.csv", index=False)
print("✅ 'movies.csv' updated with GENRES!")