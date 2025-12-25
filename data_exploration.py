import pandas as pd
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
import re
from collections import Counter
import matplotlib.pyplot as plt

DATASET_NAME = "brunokreiner/genius-lyrics"
MODEL_NAME = "distilgpt2"
SAMPLE_SIZE = 50000

SPECIAL_TOKENS = {
    "additional_special_tokens": [
        "[verse]",
        "[chorus]",
        "[bridge]",
        "[intro]",
        "[outro]",
    ]
}


def clean_text(text):
    text = text.replace('\x00', '')
    text = ''.join(char for char in text if char.isprintable())
    
    text = re.sub(r'\[Verse.*?\]', '[verse]', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Chorus.*?\]', '[chorus]', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Bridge.*?\]', '[bridge]', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Intro.*?\]', '[intro]', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Outro.*?\]', '[outro]', text, flags=re.IGNORECASE)
    
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def explore_dataset():
    print("\n" + "="*80)
    print("LYRICS DATASET EXPLORATION")
    print("="*80)
    
    print(f"\n[1] Loading dataset: {DATASET_NAME}")
    raw_dataset = load_dataset(DATASET_NAME, split='train')
    print(f"Total songs in dataset: {len(raw_dataset)}")
    
    print("\n[2] Dataset columns and info:")
    print(f"Columns: {raw_dataset.column_names}")
    print(f"Dataset size: {raw_dataset.data.nbytes / (1024**3):.2f} GB")
    
    print("\n[3] First 3 raw lyrics samples:")
    for i in range(min(3, len(raw_dataset))):
        print(f"\n--- Song {i+1} ---")
        lyrics = raw_dataset[i]['lyrics']
        preview = lyrics[:300] + "..." if len(lyrics) > 300 else lyrics
        print(preview)
    
    df = raw_dataset.to_pandas()
    df = df.dropna(subset=['lyrics'])
    df['lyrics'] = df['lyrics'].astype(str)
    
    print("\n[4] Raw lyrics statistics:")
    df['raw_length'] = df['lyrics'].str.len()
    print(f"Average lyrics length: {df['raw_length'].mean():.0f} characters")
    print(f"Min length: {df['raw_length'].min()} characters")
    print(f"Max length: {df['raw_length'].max()} characters")
    print(f"Median length: {df['raw_length'].median():.0f} characters")
    
    print("\n[5] Cleaning data...")
    df['cleaned_text'] = df['lyrics'].apply(clean_text)
    df = df[df['cleaned_text'].str.len() > 20]
    df = df.reset_index(drop=True)
    
    print(f"Songs after filtering (length > 20 chars): {len(df)}")
    
    print("\n[6] Cleaned lyrics statistics:")
    df['cleaned_length'] = df['cleaned_text'].str.len()
    print(f"Average cleaned length: {df['cleaned_length'].mean():.0f} characters")
    print(f"Min length: {df['cleaned_length'].min()} characters")
    print(f"Max length: {df['cleaned_length'].max()} characters")
    print(f"Median length: {df['cleaned_length'].median():.0f} characters")
    
    print("\n[7] First 3 cleaned lyrics samples:")
    for i in range(min(3, len(df))):
        print(f"\n--- Song {i+1} (cleaned) ---")
        preview = df.iloc[i]['cleaned_text'][:300] + "..." if len(df.iloc[i]['cleaned_text']) > 300 else df.iloc[i]['cleaned_text']
        print(preview)
    
    print("\n[8] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    print(f"Special tokens added: {list(SPECIAL_TOKENS['additional_special_tokens'])}")
    
    print("\n[9] Tokenization examples:")
    sample_lyrics = df.iloc[0]['cleaned_text']
    print(f"Sample text: {sample_lyrics[:200]}...")
    
    tokens = tokenizer.encode(sample_lyrics)
    print(f"Number of tokens: {len(tokens)}")
    print(f"First 50 token IDs: {tokens[:50]}")
    
    decoded = tokenizer.decode(tokens[:50])
    print(f"Decoded first 50 tokens: {decoded}")
    
    print("\n[10] Sampling for training...")
    if len(df) > SAMPLE_SIZE:
        df_sample = df.sample(n=SAMPLE_SIZE, random_state=42)
        print(f"Sampled {SAMPLE_SIZE} songs for training")
    else:
        df_sample = df
        print(f"Using all {len(df)} songs (less than sample size)")
    
    print("\n[11] Token statistics on sample:")
    token_counts = []
    for idx, row in df_sample.iterrows():
        tokens = tokenizer.encode(row['cleaned_text'])
        token_counts.append(len(tokens))
    
    print(f"Average tokens per song: {np.mean(token_counts):.0f}")
    print(f"Min tokens: {np.min(token_counts)}")
    print(f"Max tokens: {np.max(token_counts)}")
    print(f"Median tokens: {np.median(token_counts):.0f}")
    
    print("\n[12] Token count distribution:")
    plt.figure(figsize=(10, 6))
    plt.hist(token_counts, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Tokens per Song', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Token Count Distribution', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('token_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved token distribution plot to 'token_distribution.png'")
    plt.close()
    
    print("\n[13] Common words in dataset (top 20):")
    all_words = []
    for idx, row in df_sample.iterrows():
        words = row['cleaned_text'].lower().split()
        all_words.extend(words)
    
    word_counts = Counter(all_words)
    top_words = word_counts.most_common(20)
    for word, count in top_words:
        print(f"  {word}: {count}")
    
    print("\n[14] Structural tags found:")
    tag_counts = Counter()
    for idx, row in df_sample.iterrows():
        tags = re.findall(r'\[(verse|chorus|bridge|intro|outro)\]', row['cleaned_text'].lower())
        tag_counts.update(tags)
    
    if tag_counts:
        for tag, count in tag_counts.most_common():
            print(f"  [{tag}]: {count}")
    else:
        print("  No structural tags found in sample")
    
    print("\n[15] Sample tokenized lyrics:")
    sample_idx = 5
    sample_text = df_sample.iloc[sample_idx]['cleaned_text']
    sample_tokens = tokenizer.encode(sample_text)
    
    print(f"\nOriginal text ({len(sample_tokens)} tokens):")
    print(sample_text[:300] + "..." if len(sample_text) > 300 else sample_text)
    
    print(f"\nToken IDs (first 30): {sample_tokens[:30]}")
    print(f"\nDecoded tokens: {tokenizer.decode(sample_tokens[:30])}")
    
    print("\n" + "="*80)
    print("EXPLORATION COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    explore_dataset()
