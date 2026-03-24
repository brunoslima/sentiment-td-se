import pandas as pd
import torch
import numpy as np
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import BertTokenizer, BertModel
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler
from tqdm import tqdm

MAX_LEN = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_LABELS = 2  

def convert_excel_to_csv(file_path, csv_file_path, sheet_name=0):
    print(f"\n--- Converting Excel to CSV ---")
    try:
        print(f"Reading Excel from: {file_path}")
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        df.to_csv(csv_file_path, index=False)
        print(f"SUCCESS: Excel file converted and saved as CSV at: {file_path}")
        return file_path 
    except FileNotFoundError:
        print(f"ERROR: Excel file not found at {file_path}")
        return None
    except Exception as e:
        print(f"ERROR during conversion. Details: {e}")
        return None

def load_file(file_Path):
    print(f"--- 1.1. Reading file: {file_Path} ---")
    try:
        df = pd.read_csv(file_Path)
        return df
    except FileNotFoundError:
        print(f"ERROR: File not found at {file_Path}")
        return pd.DataFrame()

def clean_text(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def binarize_Sentiment(sentiment):
    if sentiment == 'non-negative':
        return 0
    elif sentiment in ['negative', 'mixed']:
        return 1
    return -1

def prepare_binarize_data(df):
    print("--- 1.2. Cleaning and Binarizing Data ---")
    df_cleaned = df.dropna(subset=['sentiment_final']).copy()
    df_model = df_cleaned[['abstract', 'sentiment_final']].copy()
    df_model.columns = ['satd', 'sentiment']
    df_model['satd'] = df_model['satd'].apply(clean_text)
    df_model['sentiment_id'] = df_model['sentiment'].apply(binarize_Sentiment)
    df_model = df_model[df_model['sentiment_id'] != -1]
    
    print(f"Total Binarized Samples: {len(df_model)}")
    print(df_model['sentiment_id'].value_counts())
    
    return df_model[['satd', 'sentiment_id']]

def split_construct_data_train_test(df_model, test_size=0.2, random_state=42, dir="data"):
    print("\n--- 2. Splitting and Saving Dataset ---")
    if not os.path.exists(dir):
        os.makedirs(dir)
        print(f"Output directory created: {dir}")
        
    X = df_model['satd'] 
    y = df_model['sentiment_id'] 

    x_train, x_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    train_df = pd.DataFrame({'satd': x_train, 'sentiment_id': y_train})
    test_df = pd.DataFrame({'satd': x_test, 'sentiment_id': y_test})
    
    print(f"Training: {len(train_df)} samples | Test: {len(test_df)} samples")
    
    train_file_path = os.path.join(dir, "train_data.csv")
    test_file_path = os.path.join(dir, "test_data.csv")
    
    train_df.to_csv(train_file_path, index=False)
    test_df.to_csv(test_file_path, index=False)
    
    print(f"Files saved in: {dir}/")
    
    return train_df, test_df

def get_tfidf_features(train_texts, test_texts, max_features=5000):
    print(f"\n--- 3. Creating TF-IDF Features (Max Features: {max_features}) ---")
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    x_train_tfidf = vectorizer.fit_transform(train_texts).toarray()
    x_test_tfidf = vectorizer.transform(test_texts).toarray()
    
    print(f"Training TF-IDF Shape: {x_train_tfidf.shape}")
    print(f"Test TF-IDF Shape: {x_test_tfidf.shape}")

    return x_train_tfidf, x_test_tfidf

def get_bert_features(df, model_name='bert-base-cased', batch_size=32):
    print(f"\n--- 4. Extracting BERT Embeddings (using {device}) ---")
    tokenizer = BertTokenizer.from_pretrained(model_name) 
    model = BertModel.from_pretrained(model_name)
    model.to(device)
    model.eval() 

    encoded_data = tokenizer.batch_encode_plus(
        df['satd'].tolist(),
        add_special_tokens=True,
        return_attention_mask=True,
        padding='max_length',
        truncation=True,
        max_length=MAX_LEN,
        return_tensors='pt'
    )
    
    dataset = TensorDataset(encoded_data['input_ids'], encoded_data['attention_mask'])
    dataloader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=batch_size)
    
    all_embeddings = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting"):
            input_ids, attention_mask = [t.to(device) for t in batch]
            outputs = model(input_ids, attention_mask=attention_mask)
            cls_embeddings = outputs[0][:, 0, :].cpu().numpy()
            all_embeddings.append(cls_embeddings)

    embeddings = np.concatenate(all_embeddings, axis=0)
    return embeddings, df['sentiment_id'].values

if __name__ == '__main__':
    convert_excel_to_csv("data/satd_sentiment_manual.xlsx","data/satd_sentiment_manual.csv")
    raw_df = load_file("data/satd_sentiment_manual.csv")
    
    if not raw_df.empty:
        prepared_data = prepare_binarize_data(raw_df)         
        train_df, test_df = split_construct_data_train_test(prepared_data)