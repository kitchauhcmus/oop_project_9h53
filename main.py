import os
from oop_project_9h53.readers.rating_reader import RatingReader

def main():
    cur_dir = os.path.dirname(os.path.abspath(__file__))

    file_path = os.path.join(cur_dir, "data", "ratings.csv")

    reader = RatingReader(file_path)
    ratings_data = reader.get_data()


if __name__ == "__main__":
    main()