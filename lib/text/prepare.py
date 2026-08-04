import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import DATA_DIR
from lib.common.splits import split_train_test

DATA_PATH = DATA_DIR / "IMDB Dataset.csv"


def load_imdb(path=DATA_PATH):
    """Load raw reviews + binary sentiment labels (positive=1, negative=0)."""
    df = pd.read_csv(path)
    texts = df["review"].tolist()
    labels = (df["sentiment"] == "positive").astype(int).to_numpy()
    return texts, labels


def tokenize(train_texts, test_texts, vocab_size=10000, max_len=200):
    """Fit tokenizer on TRAIN texts only, pad both splits to max_len."""
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    train_seq = tokenizer.texts_to_sequences(train_texts)
    test_seq = tokenizer.texts_to_sequences(test_texts)

    X_train = pad_sequences(train_seq, maxlen=max_len, padding="post", truncating="post")
    X_test = pad_sequences(test_seq, maxlen=max_len, padding="post", truncating="post")
    return X_train, X_test, tokenizer


def get_text_data(test_size=0.2, vocab_size=10000, max_len=200):
    """load -> split -> tokenize. Returns X_train, X_test, y_train, y_test, tokenizer."""
    texts, labels = load_imdb()
    texts_train, texts_test, y_train, y_test = split_train_test(texts, labels, test_size=test_size)
    X_train, X_test, tokenizer = tokenize(texts_train, texts_test, vocab_size=vocab_size, max_len=max_len)
    return X_train, X_test, y_train, y_test, tokenizer


def decode_tokens(tokenizer, token_ids):
    """Turn token-id sequences (real or synthetic) back into words, for qualitative inspection."""
    index_word = tokenizer.index_word
    return [
        " ".join(index_word.get(int(t), "") for t in seq if t != 0).strip()
        for seq in token_ids
    ]
