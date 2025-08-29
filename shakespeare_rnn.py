# Shakespeare RNN (LSTM) Language Model
# Author: nishant
# Spec: tokenize -> subsequences -> pad -> one-hot y -> Embedding -> LSTM(100) -> Dropout(0.1) -> Dense(vocab, softmax)
# Train with Adam / categorical_crossentropy / accuracy, default 500 epochs

import os
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import text_to_word_sequence, Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def read_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def build_sequences(text: str):
    # lowercasing as per spec; (optionally strip punctuation via text_to_word_sequence)
    lines = text.lower().split("\n")
    words = text_to_word_sequence(text.lower())
    tokenizer = Tokenizer(oov_token=None)
    tokenizer.fit_on_texts(words)

    vocabulary_size = len(tokenizer.word_index) + 1

    # encode each line into a list of word indices
    sequences = tokenizer.texts_to_sequences(lines)

    # build all prefix subsequences per line
    subsequences = []
    for seq in sequences:
        for i in range(1, len(seq)):
            subsequences.append(seq[: i + 1])

    if len(subsequences) == 0:
        raise ValueError("No subsequences produced (is your text too short?)")

    # pad to equal length
    sequence_length = max(len(s) for s in subsequences)
    sequences_padded = pad_sequences(subsequences, maxlen=sequence_length, padding="pre")

    # split into X (all but last token) and y (last token), one-hot y
    X = sequences_padded[:, :-1]
    y_idx = sequences_padded[:, -1]
    y = to_categorical(y_idx, num_classes=vocabulary_size)

    return X, y, tokenizer, vocabulary_size, sequence_length

def build_model(vocabulary_size: int, sequence_length: int):
    model = Sequential([
        Embedding(input_dim=vocabulary_size, output_dim=100, input_length=sequence_length - 1),
        LSTM(100),
        Dropout(0.1),                # 10% as required
        Dense(vocabulary_size, activation="softmax")
    ])
    model.compile(optimizer=Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def perplexity(loss):
    # Using natural log loss; keras categorical_crossentropy returns mean negative log-likelihood
    # Perplexity = exp(loss)
    return float(np.exp(loss))

def generate_text(model, tokenizer, seed_text: str, n_words: int, seq_len_minus1: int):
    result = []
    text = seed_text.lower().strip()
    for _ in range(n_words):
        encoded = tokenizer.texts_to_sequences([text])[0]
        encoded = encoded[-(seq_len_minus1):]  # keep only last seq_len-1 tokens
        pad = pad_sequences([encoded], maxlen=seq_len_minus1, padding="pre")
        pred = model.predict(pad, verbose=0)
        next_id = int(np.argmax(pred, axis=-1)[0])
        # map id -> word
        for word, wid in tokenizer.word_index.items():
            if wid == next_id:
                next_word = word
                break
        else:
            next_word = ""  # shouldn't happen if id>0
        result.append(next_word)
        text += " " + next_word
    return " ".join(result)

def save_artifacts(out_dir, model, tokenizer, sequence_length, vocabulary_size):
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "shakespeare_lstm.h5")
    tok_path   = os.path.join(out_dir, "tokenizer.json")
    meta_path  = os.path.join(out_dir, "metadata.json")

    model.save(model_path)
    with open(tok_path, "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"sequence_length": int(sequence_length),
                   "vocabulary_size": int(vocabulary_size)}, f)
    print(f"[INFO] Saved model to {model_path}")
    print(f"[INFO] Saved tokenizer to {tok_path}")
    print(f"[INFO] Saved metadata to {meta_path}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.txt", help="path to text file")
    ap.add_argument("--epochs", type=int, default=500, help="training epochs (spec = 500)")
    ap.add_argument("--batch_size", type=int, default=32, help="batch size (spec = 32)")
    ap.add_argument("--outdir", default="outputs", help="where to save model/artifacts")
    ap.add_argument("--seed", default="from fairest", help="seed text for generation after training")
    ap.add_argument("--gen_words", type=int, default=12, help="#words to generate post-training")
    return ap.parse_args()

def main():
    args = parse_args()
    text = read_text(args.data)
    X, y, tokenizer, vocab_size, seq_len = build_sequences(text)
    print(f"[INFO] vocab_size={vocab_size}, sequence_length={seq_len}, samples={X.shape[0]}")
    model = build_model(vocab_size, seq_len)
    model.summary()

    # Train
    history = model.fit(
        X, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        shuffle=True,
        verbose=2
    )

    # Evaluate (loss/accuracy on training set for simplicity; dataset is tiny)
    eval_loss, eval_acc = model.evaluate(X, y, verbose=0)
    print(f"[RESULT] Train Loss: {eval_loss:.4f} | Train Acc: {eval_acc:.4f} | Perplexity: {perplexity(eval_loss):.2f}")

    # Save artifacts
    save_artifacts(args.outdir, model, tokenizer, seq_len, vocab_size)

    # Quick sample generation
    gen = generate_text(model, tokenizer, args.seed, args.gen_words, seq_len - 1)
    print(f"[GEN] Seed: \"{args.seed}\" -> {gen}")

if __name__ == "__main__":
    # Reproducibility (best-effort)
    np.random.seed(42)
    tf.random.set_seed(42)
    main()
