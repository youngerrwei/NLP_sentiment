import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv('/home/weiziyang/code/NLP1/NLP/sentiment_scores_2023.csv')
    pd.set_option('display.max_columns', None)
    print(df.head())