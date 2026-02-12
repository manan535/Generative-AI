import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
from typing import List, Tuple

from data_preparation import load_dialogue_pairs, validate_pairs
from model import Encoder, Decoder, Seq2Seq, Attention

class Vocabulary:
    def __init__(self, freq_threshold=1):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq = {}

    def build_vocab(self, sentences: List[str]):
        for sentence in sentences:
            for word in sentence.split():
                word = word.lower().strip()
                if word:
                    self.freq[word] = self.freq.get(word, 0) + 1
        index = 4
        for word, count in self.freq.items():
            if count >= self.freq_threshold and word not in self.stoi:
                self.stoi[word] = index
                self.itos[index] = word
                index += 1

    def numericalize(self, text: str):
        return [self.stoi.get(word.lower(), self.stoi["<UNK>"]) for word in text.split()]

class ChatDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], vocab: Vocabulary):
        self.pairs = pairs
        self.vocab = vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        input_text, target_text = self.pairs[idx]
        input_seq = [self.vocab.stoi["<SOS>"]] + self.vocab.numericalize(input_text) + [self.vocab.stoi["<EOS>"]]
        target_seq = [self.vocab.stoi["<SOS>"]] + self.vocab.numericalize(target_text) + [self.vocab.stoi["<EOS>"]]
        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)

def collate_fn(batch):
    inputs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    inputs_padded = pad_sequence(inputs, padding_value=0)
    targets_padded = pad_sequence(targets, padding_value=0)
    return inputs_padded, targets_padded

from torch.amp import GradScaler, autocast

def train_epoch(model, dataloader, optimizer, criterion, device, clip=1):
    model.train()
    epoch_loss = 0
    scaler = GradScaler(device=device.type)  # use 'cuda' or 'cpu' depending on your device

    for i, (src, trg) in enumerate(dataloader):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()

        with autocast(device_type=device.type):
            output = model(src, trg)
            output_dim = output.shape[-1]
            output = output[1:].reshape(-1, output_dim)
            trg_flat = trg[1:].reshape(-1)
            loss = criterion(output, trg_flat)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

        if i % 100 == 0:
            print(f"Batch {i}/{len(dataloader)} - Loss: {loss.item():.4f}")

    return epoch_loss / len(dataloader)

def main():
    movie_lines_file = "movie_lines.txt"
    movie_conversations_file = "movie_conversations.txt"

    # Load and validate dialogue pairs
    pairs = load_dialogue_pairs(movie_lines_file, movie_conversations_file)
    pairs = validate_pairs(pairs)

    # Split into training and validation sets
    split_idx = int(0.9 * len(pairs))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    # Build or load vocabulary once
    if os.path.exists("vocab.pth"):
        vocab = torch.load("vocab.pth")
        print("Loaded vocabulary from vocab.pth")
    else:
        all_texts = [text for pair in train_pairs for text in pair]
        vocab = Vocabulary()
        vocab.build_vocab(all_texts)
        torch.save(vocab, "vocab.pth")
        print("Built and saved vocabulary to vocab.pth")

    # Create datasets and dataloaders
    dataset = ChatDataset(train_pairs, vocab)
    dataloader = DataLoader(dataset, batch_size=128, collate_fn=collate_fn, shuffle=True)
    val_dataset = ChatDataset(val_pairs, vocab)
    val_loader = DataLoader(val_dataset, batch_size=128, collate_fn=collate_fn, shuffle=False)

    EMB_DIM = 512
    HID_DIM = 768
    N_LAYERS = 3
    DROPOUT = 0.2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    attention = Attention(HID_DIM)
    encoder = Encoder(len(vocab.stoi), EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
    decoder = Decoder(len(vocab.stoi), EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, attention)
    model = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi["<PAD>"])

    checkpoint_path = "chatbot_model.pth"
    start_epoch = 0  # Set according to your training progress (0 if no epochs done)
    N_EPOCHS = 4  # Total epochs to run

    # Load checkpoint if exists
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path))
        model.train()
        print("Checkpoint loaded, resuming training.")
    else:
        print("No checkpoint found, starting from scratch.")

    for epoch in range(start_epoch, N_EPOCHS):
        print(f"Starting epoch {epoch + 1}/{N_EPOCHS}")
        loss = train_epoch(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1}/{N_EPOCHS} - Loss: {loss:.4f}")

        torch.save(model.state_dict(), checkpoint_path)
        print(f"Model checkpoint saved after epoch {epoch + 1}.")

    print("Training complete!")

if __name__ == "__main__":
    main()
