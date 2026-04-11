from torch import nn

class RNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, hidden_dim=128, num_layers=2):
        super(RNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.rnn = nn.RNN(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):

        embeds = self.embedding(x)
        out, hidden = self.rnn(embeds)
        final_votes = self.fc(out)
        return final_votes