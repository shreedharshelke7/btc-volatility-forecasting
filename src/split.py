import pandas as pd
import numpy as np
def walk_forward(har : pd.DataFrame , test_start : str = "2023-01-01"):
    start = pd.Timestamp(test_start,tz="UTC")
    first  = har.index[har["date"] >= start][0]
    for i in range(first,len(har)):
        yield range(0,i),i