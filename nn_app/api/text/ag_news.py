from pydantic import BaseModel
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torchtext.data.utils import get_tokenizer
from fastapi import APIRouter


ag_news_app = APIRouter(prefix='/news', tags=['AG_NEWS'])


class CheckNews(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, text):
    text = self.emb(text)
    _, (text, _) = self.lstm(text)
    text = text.squeeze(0)
    text_out = self.lin(text)
    return text_out


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


tokenizer = get_tokenizer("basic_english")
label_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}


vocab = torch.load('vocab_news (1).pth', map_location=device)
vocab.set_default_index(vocab["<unk>"])

model = CheckNews(len(vocab))
model.load_state_dict(torch.load('model_news (2).pth', map_location=device))
model.to(device)
model.eval()


def change_text(text):
    return [vocab[token] for token in tokenizer(text)]


def predict(text: str) -> int:
    tensor = torch.tensor(change_text(text), dtype=torch.int64).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        pred = torch.argmax(output, dim=1).item()
    return pred



class NewsBatch(BaseModel):
    texts: list[str]


@ag_news_app.post("/predict_batch")
def classify_batch(batch: NewsBatch):
    results = []
    try:
        for text in batch.texts:
            pred_label = predict(text)
            class_name = label_map[pred_label]
            results.append({"label": pred_label, "class_name": class_name})
    except Exception as e:
        return {"error": str(e)}
    return results


