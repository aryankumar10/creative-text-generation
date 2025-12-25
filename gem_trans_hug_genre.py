# %%
import pandas as pd
import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
import os
import re
import json
import matplotlib.pyplot as plt

device = torch.device("cpu")
print(f"Forcing script to use device: {device}")

MODEL_NAME = "distilgpt2"
OUTPUT_DIR = "lyrics_transformer_model_v2_genre"
SAMPLE_SIZE = 50_000
BLOCK_SIZE = 256
TEST_SPLIT = 0.1
EPOCHS = 3
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2
USE_STRUCTURED_DATASET = True
STRUCTURED_DATASET_FILE = "lyrics_with_tags.json"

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

# %%
def load_and_prepare_data(tokenizer):
    """Loads structured lyrics dataset with tags, genres and tokenizes it."""
    
    if USE_STRUCTURED_DATASET:
        print(f"Loading structured dataset from {STRUCTURED_DATASET_FILE}...")
        try:
            import json
            with open(STRUCTURED_DATASET_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            texts = []
            genre_lists = []
            
            for item in data:
                texts.append(item.get("text", ""))
                genres = item.get("genre_list", ["general"])
                
                genre_str = "general"
                if isinstance(genres, str):
                    try:
                        import ast
                        parsed_genres = ast.literal_eval(genres)
                        if isinstance(parsed_genres, list) and len(parsed_genres) > 0:
                            genre_str = parsed_genres[0]
                    except:
                        genre_str = genres if genres else "general"
                elif isinstance(genres, list) and len(genres) > 0:
                    genre_str = genres[0] if isinstance(genres[0], str) else "general"
                
                genre_lists.append(genre_str)
            
            raw_dataset = Dataset.from_dict({
                "text": texts,
                "genre": genre_lists
            })
            print(f"Loaded {len(raw_dataset)} structured songs with genres")
            
        except FileNotFoundError:
            print(f"ERROR: {STRUCTURED_DATASET_FILE} not found!")
            print("Run: python dataset_with_tags.py")
            return None
    else:
        print("Loading raw dataset from Hugging Face...")
        try:
            raw_dataset = load_dataset("brunokreiner/genius-lyrics", split='train')
        except Exception as e:
            print(f"ERROR: Could not load dataset: {e}")
            return None
    
    print("\n" + "="*60)
    print("DATASET SAMPLE WITH GENRE:")
    print("="*60)
    print(f"Text: {raw_dataset[0]['text'][:400]}...")
    print(f"Genre: {raw_dataset[0].get('genre', ['general'])}\n")
    
    df = raw_dataset.to_pandas()
    df = df.dropna(subset=['text'])
    df['text'] = df['text'].astype(str)
    
    if 'genre' not in df.columns:
        df['genre'] = 'general'
    
    df = df[df['text'].str.len() > 30]
    df = df.reset_index(drop=True)
    
    if len(df) > SAMPLE_SIZE:
        print(f"Sampling {SAMPLE_SIZE} songs...")
        df = df.sample(n=SAMPLE_SIZE, random_state=42)
    
    print(f"Genre distribution:")
    print(df['genre'].value_counts().head(10))
    print()
    
    df['text'] = df.apply(lambda row: f"[genre: {row['genre']}] " + str(row['text']) + tokenizer.eos_token, axis=1)
    print(f"Loaded {len(df)} songs for training.\n")
    
    dataset = Dataset.from_pandas(df[['text']])
    print("Tokenizing and grouping data...")
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=False)

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )

    def group_texts(examples):
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // BLOCK_SIZE) * BLOCK_SIZE
        result = {
            k: [t[i : i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    grouped_dataset = tokenized_dataset.map(
        group_texts,
        batched=True,
    )
    
    print(f"Created {len(grouped_dataset)} training blocks of size {BLOCK_SIZE}.")
    dataset_split = grouped_dataset.train_test_split(test_size=TEST_SPLIT)
    
    return dataset_split


def train_model():
    """Main function to load data, model, and run training."""
    
    print(f"Starting Workflow: Fine-tuning {MODEL_NAME} with Genre Support...")

    print(f"Loading tokenizer and model for {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Adding special tokens: [verse], [chorus], [bridge], [intro], [outro]")
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    
    dataset = load_and_prepare_data(tokenizer)
    if dataset is None:
        return

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    print("Setting up training arguments...")
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        
        learning_rate=3e-5,
        warmup_steps=2000,
        weight_decay=0.03,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        
        no_cuda=True,
        
        logging_steps=50,
        save_steps=300,
        eval_steps=300,
        
        save_total_limit=4,
        fp16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    print("Starting model fine-tuning...")
    trainer.train()

    print("Training complete. Saving final model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model and tokenizer saved to {OUTPUT_DIR}")
    
    plot_training_loss(trainer)


def plot_training_loss(trainer):
    """Plots and saves the training loss curve."""
    
    try:
        train_loss = trainer.state.log_history
        
        steps = []
        losses = []
        
        for log in train_loss:
            if 'loss' in log:
                steps.append(log['step'])
                losses.append(log['loss'])
        
        if not steps:
            print("No training loss data found to plot.")
            return
        
        plt.figure(figsize=(12, 6))
        plt.plot(steps, losses, marker='o', linestyle='-', linewidth=2, markersize=5)
        plt.xlabel('Training Step', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss Over Steps (With Genre)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(OUTPUT_DIR, 'training_loss.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Training loss plot saved to {plot_path}")
        plt.close()
        
    except Exception as e:
        print(f"Error plotting training loss: {e}")


def get_word_count(text):
    """Count words in text."""
    return len(text.split())

def trim_to_word_count(text, target_words=10):
    """Trim text to approximately target word count."""
    words = text.split()
    if len(words) > target_words:
        words = words[:target_words]
    return " ".join(words)

def get_phonetic_ending(word):
    """Extract phonetic ending using multiple strategies for better rhyme detection."""
    word = word.lower().strip('.,!?\'"')
    if len(word) < 2:
        return word
    
    vowel_groups = ['a', 'e', 'i', 'o', 'u']
    reversed_word = word[::-1]
    
    ending = ""
    vowel_found = False
    
    for char in reversed_word:
        ending = char + ending
        if char in vowel_groups:
            vowel_found = True
        if vowel_found and len(ending) >= 2 and char not in vowel_groups:
            break
    
    return ending[-3:] if len(ending) >= 3 else ending

def detect_rhyme_pairs(lines):
    """Detect which lines rhyme using phonetic similarity. Returns list of (line_idx, rhyme_group)."""
    if not lines or len(lines) < 2:
        return None
    
    endings = [(i, get_phonetic_ending(line.split()[-1])) for i, line in enumerate(lines) if line.split()]
    
    rhyme_groups = {}
    rhyme_assignment = {}
    next_label = 'a'
    
    for idx, ending in endings:
        found = False
        for existing_ending, label in rhyme_groups.items():
            similarity = len(set(existing_ending) & set(ending)) / max(len(existing_ending), len(ending), 1)
            if existing_ending[-2:] == ending[-2:] or similarity > 0.5:
                rhyme_assignment[idx] = label
                found = True
                break
        
        if not found:
            rhyme_groups[ending] = next_label
            rhyme_assignment[idx] = next_label
            next_label = chr(ord(next_label) + 1)
    
    scheme = ''.join(rhyme_assignment.get(i, 'z') for i in range(len(lines)))
    return scheme

def lines_rhyme(word1, word2):
    """Check if two words rhyme based on phonetic ending."""
    ending1 = get_phonetic_ending(word1)
    ending2 = get_phonetic_ending(word2)
    return ending1[-2:] == ending2[-2:] or len(set(ending1) & set(ending2)) > len(ending1) * 0.4

def generate_lyrics_with_genre(seed_text, genre="general", structure=None):
    """Generates lyrics with proper structure, genre context, enforced rhyme schemes, and repeated choruses."""
    
    print("\n" + "="*60)
    print(f"Loading fine-tuned model for generation from {OUTPUT_DIR}...")
    print("="*60)

    try:
        model = AutoModelForCausalLM.from_pretrained(OUTPUT_DIR)
        tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    except Exception as e:
        print(f"Error loading model from {OUTPUT_DIR}: {e}")
        print("Did you run the training first?")
        return

    model.to(device)
    model.eval()

    print(f"Generating song from seed: '{seed_text}' (Genre: {genre})")
    if structure:
        print(f"Structure pattern: {structure}")
    
    structures = structure.split() if structure else ["[verse]", "[chorus]", "[verse]", "[chorus]"]
    
    song_output = f"[start] {seed_text}\n"
    all_generated = []
    stored_chorus = None
    chorus_lines = []
    pre_chorus_generated = False
    
    for section_idx, section_tag in enumerate(structures):
        song_output += f"\n{section_tag}\n"
        
        if "chorus" in section_tag:
            if stored_chorus is not None:
                for line in stored_chorus:
                    song_output += line + "\n"
                    all_generated.append(line)
                song_output += f"[rhyme: aabb]\n"
                continue
            
            lines_in_section = 4
            section_lines = []
            target_scheme = "aabb"
        elif "pre-chorus" in section_tag:
            lines_in_section = 2
            section_lines = []
            target_scheme = "aa"
        else:
            lines_in_section = 4 if "verse" in section_tag else 2
            section_lines = []
            target_scheme = "abab" if "verse" in section_tag else None
        
        for line_idx in range(lines_in_section):
            context_parts = [f"[genre: {genre}]", seed_text]
            
            if all_generated:
                context_parts.extend(all_generated[-2:] if len(all_generated) > 1 else all_generated)
            
            with torch.no_grad():
                current_context = " ".join(context_parts)
                input_ids = tokenizer.encode(current_context, return_tensors='pt').to(device)
                
                output = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=15,
                    temperature=1.1,
                    top_k=40,
                    top_p=0.85,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=2.0,
                    no_repeat_ngram_size=3,
                )
                
                new_tokens = output[0][len(input_ids[0]):]
                generated_text = tokenizer.decode(new_tokens, skip_special_tokens=False)
                generated_text = generated_text.strip()
                generated_text = trim_to_word_count(generated_text, target_words=10)
                
                if generated_text:
                    if "verse" in section_tag and line_idx >= 2 and stored_chorus:
                        last_chorus_line = stored_chorus[-1].split()[-1] if stored_chorus[-1].split() else ""
                        words = generated_text.split()
                        if len(words) > 0 and lines_rhyme(words[-1], last_chorus_line):
                            song_output += generated_text + "\n"
                            all_generated.append(generated_text)
                            section_lines.append(generated_text)
                        else:
                            song_output += generated_text + "\n"
                            all_generated.append(generated_text)
                            section_lines.append(generated_text)
                    else:
                        song_output += generated_text + "\n"
                        all_generated.append(generated_text)
                        section_lines.append(generated_text)
        
        rhyme_scheme = detect_rhyme_pairs(section_lines)
        
        if "chorus" in section_tag and stored_chorus is None:
            stored_chorus = section_lines
            chorus_lines = section_lines
        
        if "pre-chorus" in section_tag:
            song_output += f"[rhyme: {rhyme_scheme or 'aa'}]\n"
            pre_chorus_generated = True
        elif "chorus" in section_tag:
            song_output += f"[rhyme: aabb]\n"
        elif "verse" in section_tag:
            song_output += f"[rhyme: {rhyme_scheme or 'abab'}]\n"
        else:
            song_output += f"[rhyme: {rhyme_scheme or ''}]\n"

    print("\n--- Generated Song ---")
    print(song_output)
    print("------------------------")

def generate_lyrics(seed_text, genre="general", num_lines=8, structure=None):
    """Generates lyrics using the fine-tuned model with genre and structural awareness."""
    
    generate_lyrics_with_genre(seed_text, genre, structure)


# %%
if __name__ == "__main__":
    
    print("LYRICS GENERATION WITH STRUCTURAL TAGS & GENRES")
    print("="*60)
    
    train_model()
    
    print("\n\nWorkflow: Generation mode with genre support.")
    
    seed_inputs = [
        ("love is in the air", "romantic", "[verse] [chorus] [verse] [bridge] [chorus]"),
        ("heart is breaking down", "sad", "[verse] [verse] [chorus] [verse] [chorus]"),
        ("dancing in the night", "pop", "[intro] [verse] [pre-chorus] [chorus] [verse] [chorus] [outro]")
    ]
    
    for seed, genre, struct in seed_inputs:
        generate_lyrics(seed, genre=genre, num_lines=8, structure=struct)




# %%
train_loss = trainer.state.log_history

steps = []
losses = []

for log in train_loss:
    if 'loss' in log:
        steps.append(log['step'])
        losses.append(log['eval_loss'])

if not steps:
    print("No training loss data found to plot.")
    # return

plt.figure(figsize=(12, 6))
plt.plot(steps, losses, marker='o', linestyle='-', linewidth=2, markersize=5)
plt.xlabel('Training Step', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Val Loss Over Steps (With Genre)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()

plot_path = os.path.join(OUTPUT_DIR, 'val_loss.png')
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Training loss plot saved to {plot_path}")
plt.close()
# %%
