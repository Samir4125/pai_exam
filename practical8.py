# Experiment - 8
# Aim : Text Classification using RNN

import numpy as np

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense
)

from tensorflow.keras.preprocessing.text import Tokenizer

from tensorflow.keras.preprocessing.sequence import pad_sequences


# =========================================================
# TEXT DATA
# =========================================================

texts = [
    "I love this movie",
    "This film is terrible",
    "Amazing experience",
    "Worst movie ever",
    "I enjoyed the film",
    "I hate this movie"
]

# 1 = Positive
# 0 = Negative

labels = [1, 0, 1, 0, 1, 0]


# =========================================================
# TOKENIZATION
# =========================================================

tokenizer = Tokenizer(num_words=1000)

tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

max_len = 5

X = pad_sequences(
    sequences,
    maxlen=max_len
)

y = np.array(labels)


# =========================================================
# BUILD RNN MODEL
# =========================================================

model = Sequential()

model.add(
    Embedding(
        input_dim=1000,
        output_dim=10,
        input_length=max_len
    )
)

model.add(SimpleRNN(32))

model.add(
    Dense(
        1,
        activation='sigmoid'
    )
)


# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()


# =========================================================
# TRAIN MODEL
# =========================================================

model.fit(
    X,
    y,
    epochs=10,
    batch_size=2
)


# =========================================================
# TEST MODEL
# =========================================================

test_text = ["I really love this film"]

text_seq = tokenizer.texts_to_sequences(test_text)

test_pad = pad_sequences(
    text_seq,
    maxlen=max_len
)

prediction = model.predict(test_pad)


# =========================================================
# OUTPUT
# =========================================================

if prediction > 0.5:
    print("Positive Review")
else:
    print("Negative Review")