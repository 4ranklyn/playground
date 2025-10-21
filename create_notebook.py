import json

def create_notebook(cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open('Indonesian_Image_Captioning.ipynb', 'w') as f:
        json.dump(notebook, f, indent=2)

install_cell_source = """
!pip install tensorflow transformers nltk pandas opencv-python scikit-learn google-trans-new tf-keras
""".strip().split('\\n')

cell1_source = """
import tensorflow as tf
from tensorflow.keras.layers import (
    TextVectorization, Embedding, LSTM, GRU, Dense, Input,
    LayerNormalization, MultiHeadAttention, Dropout, Add,
    Resizing, RandomCrop, RandomBrightness, RandomContrast
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.applications import (
    VGG16, ResNet50, EfficientNetB0
)
import transformers
from transformers import (
    TFViTModel, ViTFeatureExtractor,
    TFAutoModel, AutoTokenizer
)
import pandas as pd
import numpy as np
import re
import os
import cv2
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import single_meteor_score
from tqdm.auto import tqdm
import json
from sklearn.model_selection import train_test_split

# Pastikan versi transformers kompatibel
print(f"TensorFlow Version: {tf.__version__}")
print(f"Transformers Version: {transformers.__version__}")
""".strip().split('\\n')

cell2_source = """
from google_trans_new import google_translator

translator = google_translator()

captions_filepath = 'text/Flickr8k.token.id.txt'

try:
    with open(captions_filepath, 'r') as f:
        print('Translated captions file found.')
except FileNotFoundError:
    print('Translating captions...')
    with open('text/captions.txt', 'r') as f_in, open(captions_filepath, 'w') as f_out:
        for line in tqdm(f_in):
            parts = line.strip().split('\\t')
            image_id, caption = parts[0], parts[1]
            try:
                translated_caption = translator.translate(caption, lang_tgt='id')
                f_out.write(f'{image_id}\\t{translated_caption}\\n')
            except Exception as e:
                print(f"Could not translate line: {line}. Error: {e}")
""".strip().split('\\n')

cell3_source = """
def load_captions(filepath):
    captions_map = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\\t')
            if len(parts) < 2:
                continue
            image_id, caption = parts[0], parts[1:]
            image_id = image_id.split('#')[0]
            caption = ' '.join(caption)
            if image_id not in captions_map:
                captions_map[image_id] = []
            captions_map[image_id].append(caption)
    return captions_map

def clean_captions(captions_map):
    cleaned_captions = {}
    for image_id, captions_list in captions_map.items():
        cleaned_captions[image_id] = []
        for i, caption in enumerate(captions_list):
            cap = caption.lower()
            cap = re.sub(r'[^a-z\\s]', '', cap)
            cap = f'<start> {cap} <end>'
            cleaned_captions[image_id].append(cap)
    return cleaned_captions

all_captions_map = load_captions(captions_filepath)
all_captions_map_clean = clean_captions(all_captions_map)

with open('text/captions.clean.json', 'w') as f:
    json.dump(all_captions_map_clean, f)
""".strip().split('\\n')

cell4_source = """
indo_tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
vit_feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")

IMAGE_SIZE = (224, 224)
IMAGE_PATH = 'images/'
BATCH_SIZE = 64
AUTOTUNE = tf.data.AUTOTUNE
MAX_LENGTH = 64

data_augmentation = Sequential([
    RandomBrightness(factor=0.2),
    RandomContrast(factor=0.2),
    RandomCrop(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
])
""".strip().split('\\n')

cell5_source = """
with open('text/captions.clean.json', 'r') as f:
    all_captions = json.load(f)

image_paths = list(all_captions.keys())
train_paths, test_paths = train_test_split(image_paths, test_size=0.3, random_state=42)
val_paths, test_paths = train_test_split(test_paths, test_size=0.5, random_state=42)

def create_dataset(image_paths, captions_map):
    img_paths = []
    captions = []
    for path in image_paths:
        for cap in captions_map[path]:
            img_paths.append(os.path.join(IMAGE_PATH, path))
            captions.append(cap)
    return img_paths, captions

train_img_paths, train_captions = create_dataset(train_paths, all_captions)
val_img_paths, val_captions = create_dataset(val_paths, all_captions)
test_img_paths, test_captions = create_dataset(test_paths, all_captions)

def process_text(text):
    tokenized = indo_tokenizer(text, return_tensors='tf', padding='max_length', max_length=MAX_LENGTH, truncation=True)
    return tokenized['input_ids'], tokenized['attention_mask']

def process_image(path, augment=False):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE)
    if augment:
        img = data_augmentation(tf.expand_dims(img, 0))[0]
    return vit_feature_extractor(images=img, return_tensors='tf')['pixel_values'][0]

def make_tf_dataset(img_paths, captions, augment=False):
    img_dataset = tf.data.Dataset.from_tensor_slices(img_paths).map(lambda x: process_image(x, augment), num_parallel_calls=AUTOTUNE)
    cap_dataset = tf.data.Dataset.from_tensor_slices(captions).map(process_text, num_parallel_calls=AUTOTUNE)
    dataset = tf.data.Dataset.zip((img_dataset, cap_dataset))

    def map_func(img, text):
        input_ids, attention_mask = text
        return (img, input_ids[:, :-1]), input_ids[:, 1:]

    return dataset.map(map_func).batch(BATCH_SIZE).prefetch(AUTOTUNE)

train_dataset = make_tf_dataset(train_img_paths, train_captions, augment=True)
val_dataset = make_tf_dataset(val_img_paths, val_captions)
test_dataset = make_tf_dataset(test_img_paths, test_captions)
""".strip().split('\\n')

cell6_source = """
vit_model = TFViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
vit_model.trainable = False

indo_bert_model = TFAutoModel.from_pretrained("indobenchmark/indobert-base-p1")
indo_bert_embeddings = indo_bert_model.get_input_embeddings().weights[0].numpy()
vocab_size, embedding_dim = indo_bert_embeddings.shape

class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, position, d_model):
        super(PositionalEncoding, self).__init__()
        self.pos_encoding = self.positional_encoding(position, d_model)

    def get_angles(self, position, i, d_model):
        angles = 1 / tf.pow(10000, (2 * (i // 2)) / tf.cast(d_model, tf.float32))
        return position * angles

    def positional_encoding(self, position, d_model):
        angle_rads = self.get_angles(position=tf.range(position, dtype=tf.float32)[:, tf.newaxis],
                                       i=tf.range(d_model, dtype=tf.float32)[tf.newaxis, :],
                                       d_model=d_model)
        sines = tf.math.sin(angle_rads[:, 0::2])
        cosines = tf.math.cos(angle_rads[:, 1::2])
        pos_encoding = tf.concat([sines, cosines], axis=-1)[tf.newaxis, ...]
        return tf.cast(pos_encoding, tf.float32)

    def call(self, inputs):
        return inputs + self.pos_encoding[:, :tf.shape(inputs)[1], :]

class TransformerDecoderBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerDecoderBlock, self).__init__()
        self.att1 = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.att2 = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([Dense(ff_dim, activation='relu'), Dense(embed_dim)])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.layernorm3 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
        self.dropout3 = Dropout(rate)

    def call(self, inputs, encoder_output, training, look_ahead_mask):
        attn1 = self.att1(inputs, inputs, inputs, attention_mask=look_ahead_mask)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(inputs + attn1)

        attn2 = self.att2(out1, encoder_output, encoder_output)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(out1 + attn2)

        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        return self.layernorm3(out2 + ffn_output)

def create_captioning_model(num_decoder_blocks=4, num_heads=8, ff_dim=2048):
    image_input = Input(shape=(3, 224, 224), name='image_input')
    encoder_output = vit_model(image_input).last_hidden_state

    text_input = Input(shape=(None,), dtype='int32', name='text_input')
    text_embedding_layer = Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        weights=[indo_bert_embeddings],
        trainable=False,
        mask_zero=True
    )
    decoder_embeddings = text_embedding_layer(text_input)
    pos_encoding = PositionalEncoding(position=vocab_size, d_model=embedding_dim)(decoder_embeddings)

    decoder_output = pos_encoding
    for _ in range(num_decoder_blocks):
        decoder_output = TransformerDecoderBlock(embedding_dim, num_heads, ff_dim)(decoder_output, encoder_output, training=True, look_ahead_mask=None)

    final_output = Dense(vocab_size, activation='softmax')(decoder_output)

    model = Model(inputs=[image_input, text_input], outputs=final_output)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

captioning_model = create_captioning_model()
captioning_model.summary()
""".strip().split('\\n')

cell7_source = """
checkpoint_path = "./checkpoints/captioning_model"
model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_weights_only=True,
    monitor='val_loss',
    mode='min',
    save_best_only=True)

early_stopping_callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True)

history = captioning_model.fit(
    train_dataset,
    epochs=20,
    validation_data=val_dataset,
    callbacks=[model_checkpoint_callback, early_stopping_callback])
""".strip().split('\\n')

cell8_source = """
captioning_model.load_weights(checkpoint_path)

def generate_caption(image_path):
    img_tensor = process_image(image_path)
    img_tensor = tf.expand_dims(img_tensor, 0)

    start_token = indo_tokenizer.cls_token_id
    end_token = indo_tokenizer.sep_token_id

    decoder_input = [start_token]
    output = tf.expand_dims(decoder_input, 0)

    for i in range(MAX_LENGTH):
        predictions = captioning_model([img_tensor, output], training=False)
        predictions = predictions[:, -1:, :]
        predicted_id = tf.cast(tf.argmax(predictions, axis=-1), tf.int32)

        if predicted_id == end_token:
            return tf.squeeze(output, axis=0)

        output = tf.concat([output, predicted_id], axis=-1)

    return tf.squeeze(output, axis=0)

def evaluate_model():
    hypotheses = []
    references = []

    for img_path in tqdm(test_paths):
        generated_caption_ids = generate_caption(os.path.join(IMAGE_PATH, img_path))
        generated_caption = indo_tokenizer.decode(generated_caption_ids.numpy(), skip_special_tokens=True)
        hypotheses.append(generated_caption.split())

        reference_captions = [cap.replace('<start> ', '').replace(' <end>', '').split() for cap in all_captions[img_path]]
        references.append(reference_captions)

    bleu_score = corpus_bleu(references, hypotheses)
    meteor_scores = [single_meteor_score(ref[0], hyp) for ref, hyp in zip(references, hypotheses)]
    avg_meteor_score = np.mean(meteor_scores)

    print(f"BLEU Score: {bleu_score}")
    print(f"METEOR Score: {avg_meteor_score}")

evaluate_model()
""".strip().split('\\n')

cells = [
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": install_cell_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell4_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell5_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell6_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell7_source},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell8_source},
]

create_notebook(cells)
