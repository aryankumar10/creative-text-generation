import pandas as pd
import numpy as np
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer
import re
import json

DATASET_NAME = "brunokreiner/genius-lyrics"
OUTPUT_FILE = "lyrics_with_tags.json"
SAMPLE_SIZE = 50000

SPECIAL_TOKENS = {
    "additional_special_tokens": [
        "[start]",
        "[verse]",
        "[pre-chorus]",
        "[chorus]",
        "[bridge]",
        "[outro]",
        "[end]",
        "[instrumental]",
        "[intro]"
    ]
}

def tag_structures_regex(text: str) -> str:
    if not text:
        return ""
        
    # Clean null bytes
    text = text.replace('\x00', '')
    
    replacements = [
        # Verse X (e.g., "Verse 1", "[Verse 1]", "V1")
        (r'\[?\b(verse|v)\.?\s*(\d+)\b\]?:?', r' [verse \2] '),
        
        # Chorus (e.g., "Chorus", "[Chorus]", "Hook", "Chrous" typo)
        (r'\[?\b(chorus|hook|chrous)\b\]?:?', r' [chorus] '),
        
        # Pre-Chorus
        (r'\[?\b(pre[- ]?chorus)\b\]?:?', r' [pre-chorus] '),
        
        # Bridge
        (r'\[?\b(bridge)\b\]?:?', r' [bridge] '),
        
        # Intro
        (r'\[?\b(intro)\b\]?:?', r' [intro] '),
        
        # Outro
        (r'\[?\b(outro)\b\]?:?', r' [outro] '),
        
        # Instrumental/Solo
        (r'\[?\b(instrumental|solo|guitar solo|break)\b\]?:?', r' [instrumental] '),
        
        # Generic Verse
        (r'\[\b(verse)\b\]', r' [verse] '), 
    ]
    
    # Apply replacements
    for pattern, tag in replacements:
        text = re.sub(pattern, tag, text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def process_lyrics(lyrics_text: str) -> str:
    """Pipeline to process a single song
    """

    if not lyrics_text:
        return "[start] [end]"
    
    # Filter non-printable chars
    text = ''.join(char for char in lyrics_text if char.isprintable() or char == '\n')
    
    # Apply structural tagging
    text_with_tags = tag_structures_regex(text)
    
    # Wrap in Start/End tokens
    return f"[start] {text_with_tags} [end]"

def create_structured_dataset():
    print("\n" + "="*80)
    print("CREATING DATASET")
    print("="*80)
    
    try:
        raw_dataset = load_dataset(DATASET_NAME, split='train')
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print(f"Total songs: {len(raw_dataset)}")
    print(f"Dataset columns: {raw_dataset.column_names}")
    
    df = raw_dataset.to_pandas()
    df = df.dropna(subset=['lyrics'])
    df['lyrics'] = df['lyrics'].astype(str)
    
    # Extract genres as list from genres_list if available
    if 'genres_list' in df.columns:
        def extract_genres(genres):
            if pd.isna(genres):
                return ["general"]
            if isinstance(genres, list):
                if genres and len(genres) > 0:
                    return genres if all(isinstance(g, str) for g in genres) else ["general"]
                return ["general"]
            if isinstance(genres, str):
                return [genres] if genres else ["general"]
            return ["general"]
        
        df['genre_list'] = df['genres_list'].apply(extract_genres)
    elif 'tags' in df.columns:
        def extract_genres(tags):
            if pd.isna(tags):
                return ["general"]
            if isinstance(tags, list):
                return tags if tags else ["general"]
            if isinstance(tags, str):
                return [tags] if tags else ["general"]
            return ["general"]
        
        df['genre_list'] = df['tags'].apply(extract_genres)
    else:
        df['genre_list'] = [["general"] for _ in range(len(df))]
    
    # Filter short songs
    df = df[df['lyrics'].str.len() >= 50]
    
    # creating separate entries for each target genre in multi-genre songs
    print(f"\nBefore filtering: {len(df)} songs")
    TARGET_GENRES = {"pop", "rock", "sad", "romantic", "country"}
    
    expanded_data = []
    for idx, row in df.iterrows():
        genre_list = row['genre_list']
        # print(type(genre_list), genre_list, genre_list[0], type(genre_list[0]))
        if not genre_list or len(genre_list) == 0:
            continue
        
        genres_found = []
        for genre in genre_list:
            genre_lower = genre.lower()
            for target_gen in TARGET_GENRES:
                if target_gen in genre_lower:
                    genres_found.append(target_gen)
            # if genre_lower in TARGET_GENRES:
                # genres_found.append(genre_lower)
        
        for target_genre in genres_found:
            expanded_data.append({
                'lyrics': row['lyrics'],
                'text_with_tags': row['text_with_tags'] if 'text_with_tags' in row else None,
                'genre_list': [target_genre]
            })
    
    if expanded_data:
        df = pd.DataFrame(expanded_data)
    else:
        df = pd.DataFrame()
    
    print(f"After filtering to target genres: {len(df)} songs")
    
    # Sample if needed
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=42)
    
    df['text_with_tags'] = df['lyrics'].apply(process_lyrics)
    print(df.iloc[0]['text_with_tags'][:500])
    
    output_data = [{"text": text, "genre_list": genres} for text, genres in zip(df['text_with_tags'], df['genre_list'])]
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    print("SAVED")
    
    # Tokenizer check
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    print(f"Added {len(SPECIAL_TOKENS['additional_special_tokens'])} special tokens.")
    
    # songs with general/unknown genre
    general_songs = df[df['genre_list'].apply(lambda x: 'general' in x or len(x) == 0)]
    print(f"Total songs with unknown genre: {len(general_songs)}")
    
    # Genre statistics
    from collections import Counter
    print("\nGenre Statistics:")

    all_genres = []
    for genre_list in df['genre_list']:
        all_genres.extend(genre_list)
        
    genre_counts = Counter(all_genres)
    for genre, count in genre_counts.most_common(15):
        print(f"  {genre}: {count}")

if __name__ == "__main__":
    create_structured_dataset()

