import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Bidirectional,
    Concatenate,
    Dense,
    Embedding,
    GlobalMaxPooling1D,
    Input,
    LSTM,
    LayerNormalization,
)
from transformers import TFAutoModel


class GloveClassifierChainModel:
    @staticmethod
    def shared_layers(word_input, pos_input, wordsList, wordVectors, posList, posVectors, W, U=None, with_pos=True):
        word_embed = Embedding(len(wordsList), W, weights=[np.array(wordVectors)], trainable=False)(word_input)
        if with_pos:
            pos_embed = Embedding(len(posList), 20, weights=[np.array(posVectors)], trainable=False)(pos_input)
            x = Concatenate()([word_embed, pos_embed])
        else:
            x = word_embed
        return BatchNormalization()(x)

    @staticmethod
    def lstm_stack(input_layer, U, layers=1):
        x = input_layer
        for _ in range(max(layers, 1)):
            residual = Dense(U * 2)(x)
            x = Bidirectional(LSTM(U, return_sequences=True))(residual)
            x = Add()([residual, x])
            x = LayerNormalization()(x)
        return GlobalMaxPooling1D()(x)

    @staticmethod
    def build_model(wordsList, wordVectors, posList, posVectors, W, U, Number_label, layers=1, with_pos=True, maxlen=20):
        previous = Input(shape=(Number_label,), name="previous_labels")
        word_input = Input(shape=(maxlen,), name="word_input")
        pos_input = Input(shape=(maxlen,), name="pos_input") if with_pos else None

        x = GloveClassifierChainModel.shared_layers(
            word_input, pos_input, wordsList, wordVectors, posList, posVectors, W, U, with_pos
        )
        x = GloveClassifierChainModel.lstm_stack(x, U, layers)
        x = Concatenate()([x, previous])
        output = Dense(1, activation="sigmoid", name="outputs")(x)

        inputs = [previous, word_input] if not with_pos else [previous, word_input, pos_input]
        model = keras.Model(inputs=inputs, outputs=output)
        model.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
        return model


class BertClassifierChainModel:
    @staticmethod
    def build_model(U, n_layers=1, maxlen=20, Number_label=None, clear_session=True):
        """建立鏈上第 j 個分類器。

        Number_label 是這個分類器之前已預測的標籤數（第 j 個分類器傳 j）。
        給定時會多一個 ``previous_labels`` 輸入並接在 LSTM 輸出後，與 GloVe 版相同；
        鏈上第一個分類器沒有前一個標籤，傳 None 或 0。
        以前 BERT 版完全沒有這個輸入，訓練出來的其實是 BR。
        """
        if clear_session:
            K.clear_session()
        bert = TFAutoModel.from_pretrained("bert-base-cased")

        input_ids = Input(shape=(maxlen,), name="input_ids", dtype="int32")
        mask = Input(shape=(maxlen,), name="attention_mask", dtype="int32")
        previous = Input(shape=(Number_label,), name="previous_labels") if Number_label else None

        x = bert.bert(input_ids, attention_mask=mask)[0]
        x = BatchNormalization()(x)

        for _ in range(max(n_layers, 1)):
            residual = Dense(U * 2)(x)
            x = Bidirectional(LSTM(U, return_sequences=True))(residual)
            x = Add()([residual, x])
            x = LayerNormalization()(x)

        x = GlobalMaxPooling1D()(x)
        if previous is not None:
            x = Concatenate()([x, previous])
        output = Dense(1, activation="sigmoid", name="outputs")(x)

        inputs = [input_ids, mask] if previous is None else [previous, input_ids, mask]
        model = tf.keras.Model(inputs=inputs, outputs=output)
        bert.trainable = False

        acc = tf.keras.metrics.BinaryAccuracy(name="accuracy")
        model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=[acc])

        return model


CreateGloveModel = GloveClassifierChainModel
CreateBertModel = BertClassifierChainModel
CreateModel = BertClassifierChainModel
