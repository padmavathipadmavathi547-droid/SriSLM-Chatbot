# Run on your own computer:  pip install torch   then   python chat.py
import sys, glob, torch
from model import load_checkpoint, ask

path = sys.argv[1] if len(sys.argv) > 1 else glob.glob("*.pt")[0]
device = "cuda" if torch.cuda.is_available() else "cpu"
net, stoi, chars = load_checkpoint(path, device)
print("Loaded", path, "- type 'quit' to exit")
while True:
    q = input("You: ")
    if q.strip().lower() in ("quit", "exit"):
        break
    print("Bot:", ask(net, stoi, chars, q, device))
