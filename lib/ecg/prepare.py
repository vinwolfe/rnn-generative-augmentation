import pandas as pd

from config import DATA_DIR

_DATA_DIR = DATA_DIR / "heartbeat"
TRAIN_PATH = _DATA_DIR / "mitbih_train.csv"
TEST_PATH = _DATA_DIR / "mitbih_test.csv"


def load_ecg(train_path=TRAIN_PATH, test_path=TEST_PATH):
    """mitbih_train/test.csv already come pre-split; last column is the class label."""
    train = pd.read_csv(train_path, header=None)
    test = pd.read_csv(test_path, header=None)

    X_train = train.iloc[:, :-1].to_numpy()
    y_train = train.iloc[:, -1].to_numpy().astype(int)
    X_test = test.iloc[:, :-1].to_numpy()
    y_test = test.iloc[:, -1].to_numpy().astype(int)
    return X_train, X_test, y_train, y_test


def get_ecg_data():
    """load only — values are already 0-1 scaled in the source files, no extra normalization needed."""
    return load_ecg()
