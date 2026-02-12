import torch
import os
import sys
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from model import Encoder, Decoder, Seq2Seq, Attention
    from train import Vocabulary
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)


class ChatBot:
    def __init__(self, model_path="chatbot_model_best.pth", vocab_path="vocab_best.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.vocab = self.load_vocab(vocab_path)
        if self.vocab is None:
            return
        self.model = self.load_model(model_path)
        if self.model is None:
            return
        print("Chatbot initialized successfully!")

    def load_vocab(self, vocab_path):
        if not os.path.exists(vocab_path):
            print(f"Vocabulary file '{vocab_path}' not found!")
            return None
        try:
            vocab = torch.load(vocab_path, map_location=self.device)
            for token in ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]:
                if token not in vocab.stoi:
                    raise ValueError(f"Missing token: {token}")
            return vocab
        except Exception as e:
            print(f"Error loading vocabulary: {e}")
            return None

    def load_model(self, model_path):
        if not os.path.exists(model_path):
            print(f"Model file '{model_path}' not found!")
            return None
        try:
            INPUT_DIM = len(self.vocab.stoi)
            OUTPUT_DIM = len(self.vocab.stoi)
            EMB_DIM = 512
            HID_DIM = 768
            N_LAYERS = 3
            DROPOUT = 0.2
            attention = Attention(HID_DIM)
            encoder = Encoder(INPUT_DIM, EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
            decoder = Decoder(OUTPUT_DIM, EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, attention)
            model = Seq2Seq(encoder, decoder, self.device).to(self.device)
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

    def preprocess_input(self, text):
        if not text or not text.strip():
            return ""
        return ' '.join(text.strip().lower().split())

    def numericalize_text(self, text):
        if not text:
            return []
        return [self.vocab.stoi.get(word, self.vocab.stoi["<UNK>"]) for word in text.split()]

    def nucleus_sampling(self, output, top_p=0.9):
        probs = F.softmax(output, dim=1).squeeze(0)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=0)

        # Remove tokens with cumulative probability above top_p
        cutoff = cumulative_probs > top_p
        cutoff[1:] = cutoff[:-1].clone()
        cutoff[0] = False

        filtered_probs = sorted_probs.clone()
        filtered_probs[cutoff] = 0
        filtered_probs /= filtered_probs.sum()

        next_token = torch.multinomial(filtered_probs, 1)
        return sorted_indices[next_token].item()

    def beam_search_decode(self, encoder_outputs, hidden, beam_width=3, max_len=50):
        sequences = [([self.vocab.stoi["<SOS>"]], 0.0, hidden)]  # (tokens, score, hidden)

        for _ in range(max_len):
            all_candidates = []

            for seq, score, hidden_state in sequences:
                trg_tensor = torch.LongTensor([seq[-1]]).to(self.device)
                output, hidden_new = self.model.decoder(trg_tensor, hidden_state, encoder_outputs)
                log_probs = F.log_softmax(output, dim=1).squeeze(0)

                top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                for i in range(beam_width):
                    token = top_indices[i].item()
                    token_score = top_log_probs[i].item()
                    candidate = (seq + [token], score + token_score, hidden_new)
                    all_candidates.append(candidate)

            ordered = sorted(all_candidates, key=lambda tup: tup[1], reverse=True)
            sequences = ordered[:beam_width]

            # Stop if all sequences end with <EOS>
            if all(seq[-1] == self.vocab.stoi["<EOS>"] for seq, _, _ in sequences):
                break

        best_seq = sequences[0][0]
        return best_seq

    def translate_sentence(self, sentence, max_len=50, decode_strategy="beam", beam_width=3, top_p=0.9):
        if self.model is None or self.vocab is None:
            return "Model not loaded properly."
        sentence = self.preprocess_input(sentence)
        if not sentence:
            return "Please provide a valid input."
        with torch.no_grad():
            tokens = self.numericalize_text(sentence)
        if not tokens:
            return "Unable to process input."
        tokens = [self.vocab.stoi["<SOS>"]] + tokens + [self.vocab.stoi["<EOS>"]]
        src = torch.LongTensor(tokens).unsqueeze(1).to(self.device)
        encoder_outputs, hidden = self.model.encoder(src)

        if decode_strategy == "beam":
            trg_indexes = self.beam_search_decode(
                encoder_outputs, hidden, beam_width=beam_width, max_len=max_len
            )
        else:
            trg_indexes = [self.vocab.stoi["<SOS>"]]
            for _ in range(max_len):
                trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(self.device)
                output, hidden = self.model.decoder(trg_tensor, hidden, encoder_outputs)
                pred_token = self.nucleus_sampling(output, top_p=top_p)
                trg_indexes.append(pred_token)
                if pred_token == self.vocab.stoi["<EOS>"]:
                    break

        response_tokens = []
        for idx in trg_indexes[1:]:  # Skip <SOS>
            token = self.vocab.itos.get(idx, "<UNK>")
            if token == "<EOS>":
                break
            if token not in ["<PAD>", "<UNK>"]:
                response_tokens.append(token)

        response = ' '.join(response_tokens).strip()
        if response:
            response = response[0].upper() + response[1:]
            if response[-1] not in ".!?":
                response += "."
        return response if response else "I'm not sure how to respond to that."


    def chat(self):
        if self.model is None or self.vocab is None:
            print("Cannot start chat - model not loaded properly.")
            return
        print("\n" + "="*50)
        print("🤖 CHATBOT READY!")
        print("="*50)
        print("Type 'quit', 'exit', or 'bye' to end the conversation.")
        print("Type 'help' for usage tips.")
        print("-"*50)
        while True:
            try:
                user_input = input("\n You: ").strip()
                if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
                    print("Chatbot: Goodbye! Thanks for chatting! 👋")
                    break
                elif user_input.lower() in ['help', '?']:
                    print("Chatbot: I'm a conversational AI trained on movie dialogues.")
                    print("         Just type naturally and I'll try to respond!")
                    print("         Commands: 'quit'/'exit'/'bye' to quit, 'help' for this message.")
                    continue
                elif not user_input:
                    print("Chatbot: Please say something! 😊")
                    continue
                # You can switch decode_strategy here: "beam" or "nucleus"
                response = self.translate_sentence(user_input, decode_strategy="beam")
                print(f"Chatbot: {response}")
            except KeyboardInterrupt:
                print("\n\nChatbot: Goodbye! 👋")
                break
            except EOFError:
                print("\n\nChatbot: Chat ended. Goodbye! 👋")
                break
            except Exception as e:
                print(f"Error: {e}")
                continue


def main():
    print("🚀 Starting Chatbot...")
    model_files = ["chatbot_model_best.pth", "chatbot_model_final.pth", "chatbot_model.pth"]
    vocab_files = ["vocab_best.pth", "vocab_final.pth", "vocab.pth"]

    chatbot = None
    for model_file, vocab_file in zip(model_files, vocab_files):
        if os.path.exists(model_file) and os.path.exists(vocab_file):
            print(f"Found model files: {model_file}, {vocab_file}")
            chatbot = ChatBot(model_file, vocab_file)
            if chatbot.model is not None:
                break

    if chatbot is None or chatbot.model is None:
        print("\n❌ ERROR: No valid model files found!")
        print("Please run the training script first:\n   python train.py")
        return

    chatbot.chat()


if __name__ == "__main__":
    main()
