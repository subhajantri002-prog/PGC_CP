
import torch
import torch.nn as nn


class AgriRNN(nn.Module):

    def __init__(
        self,
        vocab_size=84,
        embedding_dim=64,
        hidden_size=128,
        sensor_features=4,
        num_classes=5
    ):
        super(AgriRNN, self).__init__()

        # Text processing
        self.embedding = nn.Embedding(
            vocab_size + 2,
            embedding_dim,
            padding_idx=0
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Sensor processing
        self.sensor_layer = nn.Sequential(
            nn.Linear(sensor_features, 32),
            nn.ReLU()
        )

        # Combined classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, text, sensors):

        embedded = self.embedding(text)

        _, hidden = self.rnn(embedded)

        text_features = hidden[-1]

        sensor_features = self.sensor_layer(sensors)

        combined = torch.cat(
            (text_features, sensor_features),
            dim=1
        )

        output = self.classifier(combined)

        return output


if __name__ == "__main__":

    model = AgriRNN()

    sample_text = torch.randint(0, 86, (4, 30))
    sample_sensors = torch.randn(4, 4)

    output = model(sample_text, sample_sensors)

    print("RNN MODEL CREATED SUCCESSFULLY!")
    print("Model:", model)
    print("Output shape:", output.shape)
    print("Expected shape: torch.Size([4, 5])")
