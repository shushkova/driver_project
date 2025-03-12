import os
from pathlib import Path

import pandas as pd


def make_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def check_file_existence_by_prefix(folder_path: str, prefix: str) -> bool:
    for File in os.listdir(folder_path):
        if File.startswith(prefix):
            return True
    return False


def execute(fun, result_path, *args):
    if os.path.isfile(result_path):
        return pd.read_csv(result_path, index_col="index")
    df = fun(*args)
    df.to_scv(result_path, index_label="index")
    return df
