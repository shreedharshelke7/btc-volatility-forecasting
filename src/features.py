import pandas as pd 
import numpy as np 

def make_har_features(daily : pd.DataFrame,var_col:str='r_var')->pd.DataFrame:
    d = daily.sort_values('date').reset_index(drop=True).copy()
    v = d[var_col]
    d["log_rv_d"] = np.log(v)
    d["log_rv_w"] = np.log(v.rolling(5).mean())
    d["log_rv_m"] = np.log(v.rolling(22).mean())
    d["log_target"] = np.log(v).shift(-1)
    d["target_date"] = d["date"].shift(-1)
    
    return d.dropna(subset=["log_rv_d", "log_rv_w", "log_rv_m", "log_target"]).reset_index(drop=True)