import tkinter as tk
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Importing the RNN blueprint from your model.py file
from model import RNN


def create_vocab(filepath, max_words=2000):
    with open(filepath, 'r', encoding='utf-8') as f:
        # Read all words, preserving the sorted frequency order
        raw_words = f.read().splitlines()

    filtered_words = []

    # Go through the most common words first
    for word in raw_words:
        # Only keep words between 2 and 6 letters long
        if 2 <= len(word) <= 6:
            filtered_words.append(word)

        # Stop once we have our top perfect, simple words
        if len(filtered_words) == max_words:
            break

    # Glue them together with spaces so the model learns word boundaries
    text = " ".join(filtered_words)

    chars = sorted(list(set(text)))
    char_to_int = {c: i for i, c in enumerate(chars)}
    int_to_char = {i: c for i, c in enumerate(chars)}

    print(f"Original dictionary: {len(raw_words)} words.")
    print(f"Filtered dictionary: {len(filtered_words)} common, short words.")
    print(f"Total unique characters (Vocabulary): {len(chars)}")

    # Returning filtered_words so our UI can use it as a spell-checker dictionary
    return text, chars, char_to_int, int_to_char, filtered_words


def prepare_sequences(encoded_text, seq_length=50):
    x_sequences = []
    y_targets = []

    for i in range(0, len(encoded_text) - seq_length, seq_length):
        x = encoded_text[i: i + seq_length]
        y = encoded_text[i + 1: i + 1 + seq_length]

        x_sequences.append(x)
        y_targets.append(y)

    x_data = torch.tensor(x_sequences)
    y_data = torch.tensor(y_targets)

    return x_data, y_data


def train_model(model, x_data, y_data, criterion, optimizer, device, epochs=300):
    print("Starting high-speed batched training...")
    dataset = TensorDataset(x_data, y_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    for epoch in range(epochs):
        running_loss = 0.0

        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            outputs = model(x)

            outputs = outputs.view(-1, outputs.size(-1))
            y = y.view(-1)

            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Print every 10 epochs to keep the console clean
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), 'autocomplete_rnn.pth')
    print("Model saved successfully!")


def predict_next_chars(model, input_text, char_to_int, int_to_char, device, top_k=3):
    model.eval()
    with torch.no_grad():
        indices = [char_to_int[c] for c in input_text if c in char_to_int]
        if len(indices) == 0:
            return []

        x = torch.tensor(indices).unsqueeze(0).to(device)
        outputs = model(x)
        last_word_logits = outputs[0, -1, :]
        probs, top_indices = torch.topk(last_word_logits, k=top_k)
        predicted_chars = [int_to_char[i.item()] for i in top_indices]

        return predicted_chars


def get_word_suggestions(model, current_text, char_to_int, int_to_char, device, valid_words, num_suggestions=3):
    # 1. Ask the RNN for the top most likely NEXT letters (grab a few extra just in case)
    first_chars = predict_next_chars(model, current_text, char_to_int, int_to_char, device, top_k=num_suggestions + 2)

    suggestions = []

    for char in first_chars:
        if char == " ":
            # If the RNN predicts a space, it thinks the word is done.
            if current_text in valid_words and current_text not in suggestions:
                suggestions.append(current_text)
            continue

        # The prefix the user would have if they typed this next letter
        prefix = current_text + char

        # 2. Ask the Dictionary to flawlessly finish the word!
        for word in valid_words:
            if word.startswith(prefix) and word not in suggestions:
                suggestions.append(word)
                break  # Found the most common word for this prefix, move to the next letter!

    # Fallback: If the RNN guessed weird letters and we don't have 3 suggestions yet,
    # fill the remaining button slots with the most common dictionary words that match what the user typed.
    if len(suggestions) < num_suggestions:
        for word in valid_words:
            if word.startswith(current_text) and word not in suggestions:
                suggestions.append(word)
            if len(suggestions) >= num_suggestions:
                break

    return suggestions[:num_suggestions]


def run_app():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Prepare Data (Now unpacking 5 variables!)
    text, chars, char_to_int, int_to_char, valid_words = create_vocab('google-10000-english.txt')
    encoded_text = [char_to_int[c] for c in text]
    x_data, y_data = prepare_sequences(encoded_text, seq_length=50)

    # 2. Initialize Model
    model = RNN(vocab_size=len(chars), num_layers=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 3. Train Model (Forced fresh training because vocab size changed)
    print("Training a fresh model on the new filtered dictionary...")
    train_model(model, x_data, y_data, criterion, optimizer, device, epochs=300)

    # 4. Build Interactive UI
    root = tk.Tk()
    root.title("RNN Autocomplete")
    root.geometry("450x250")

    text_entry = tk.Entry(root, font=("Arial", 24))
    text_entry.pack(pady=20)

    button_frame = tk.Frame(root)
    button_frame.pack(pady=10)

    def insert_word(word):
        if not word: return

        current_text = text_entry.get()
        last_space_idx = current_text.rfind(" ")

        if last_space_idx == -1:
            base_text = ""
        else:
            base_text = current_text[:last_space_idx + 1]

        new_text = base_text + word + " "

        # Clear and insert the full string
        text_entry.delete(0, tk.END)
        text_entry.insert(0, new_text)

        # Move cursor to the end
        text_entry.icursor(tk.END)

        # Clear buttons after selection
        btn1.config(text="")
        btn2.config(text="")
        btn3.config(text="")

    # Create buttons
    btn1 = tk.Button(button_frame, text="", font=("Arial", 14), width=12,
                     command=lambda: insert_word(btn1.cget("text")))
    btn1.pack(side=tk.LEFT, padx=5)

    btn2 = tk.Button(button_frame, text="", font=("Arial", 14), width=12,
                     command=lambda: insert_word(btn2.cget("text")))
    btn2.pack(side=tk.LEFT, padx=5)

    btn3 = tk.Button(button_frame, text="", font=("Arial", 14), width=12,
                     command=lambda: insert_word(btn3.cget("text")))
    btn3.pack(side=tk.LEFT, padx=5)

    def handle_keypress(event):
        # Ignore spacebar, backspace, and navigation keys
        if event.keysym in ['space', 'BackSpace', 'Left', 'Right', 'Up', 'Down']:
            if not text_entry.get() or text_entry.get().endswith(" "):
                btn1.config(text="")
                btn2.config(text="")
                btn3.config(text="")
            return

        current_text = text_entry.get()
        current_word = current_text.split(" ")[-1]

        if len(current_word) > 0:
            # Pass 'valid_words' into our new hybrid suggestion engine
            suggestions = get_word_suggestions(model, current_word, char_to_int, int_to_char, device, valid_words)

            btn1.config(text=suggestions[0] if len(suggestions) >= 1 else "")
            btn2.config(text=suggestions[1] if len(suggestions) >= 2 else "")
            btn3.config(text=suggestions[2] if len(suggestions) >= 3 else "")
        else:
            btn1.config(text="")
            btn2.config(text="")
            btn3.config(text="")

    text_entry.bind("<KeyRelease>", handle_keypress)
    root.mainloop()


if __name__ == "__main__":
    run_app()