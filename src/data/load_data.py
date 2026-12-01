import pandas as pd

def load_fd001(path):
    cols = ['id','cycle','setting1','setting2','setting3'] + \
           [f's{i}' for i in range(1,22)]

    df = pd.read_csv(path, sep='\s+', header=None)
    df.columns = cols
    return df
