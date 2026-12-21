"""A stripped-down version of sign_detect.SignLSTM: 3 LSTM layers, then 3 Dense layers.

No frame preparation, standardization, feature selection or dropout: the raw
frames go straight into the LSTMs.

forward takes the same (x, lengths) as SignLSTM, so sign_detect.make_batch and
sign_detect.predict work with it unchanged.

Run it to train on the records in DATA_PATH (.env):
    uv run python -m asl_data.simple_model --epochs 50
"""
import argparse
import os
import re

import numpy as np
import torch
from dotenv import load_dotenv
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter

# from SignDetect import DEVICE, get_timestamp, load_actions
# from asl_data.train import KeypointDataset, collate, list_records, split_records

from sklearn.model_selection import train_test_split

class SimpleLSTM(nn.Module):
    """LSTM 256 -> LSTM 256 -> LSTM 256 -> Dense 256 (ReLU) -> Dense 128 (ReLU) -> Dense n_classes.

    x is a padded batch, shape (batch, frames, n_features); lengths holds each
    sequence's real frame count. Packing makes the LSTMs skip the padding, so
    the output is read at each video's last real frame, not at its padding.
    """
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, 256, batch_first=True)
        self.lstm2 = nn.LSTM(256, 256, batch_first=True)
        self.lstm3 = nn.LSTM(256, 256, batch_first=True)
        self.dense1 = nn.Linear(256, 256)
        self.dense2 = nn.Linear(256, 128)
        self.dense3 = nn.Linear(128, n_classes)  # logits; apply softmax outside
        self.relu = nn.ReLU()

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm1(packed)
        packed, _ = self.lstm2(packed)
        _, (h_n, _) = self.lstm3(packed)
        x = h_n[-1]  # last LSTM's hidden state at each video's last real frame
        x = self.relu(self.dense1(x))
        x = self.relu(self.dense2(x))
        return self.dense3(x)


def train(epochs=50, batch_size=32, learning_rate=0.001):
    actions = []
    load_dotenv()
    # data_path = os.getenv('DATA_PATH')
    # if not data_path:
    #     raise SystemExit('DATA_PATH is not set (add it to .env).')

    # Data: every DATA_PATH/WORD/n.npy record, split into train and test
    # actions = load_actions(data_path)
    # paths, labels = list_records(data_path, actions)
    # X_train, y_train, X_test, y_test = split_records(paths, labels)
    # print(f'Device: {DEVICE}, {len(actions)} words, {len(X_train)} train / {len(X_test)} test records')
    # # collate pads each batch to its longest record and returns (x, lengths, y)
    # train_loader = DataLoader(KeypointDataset(X_train, y_train), batch_size=batch_size,
    #                           shuffle=True, collate_fn=collate)
    # test_loader = DataLoader(KeypointDataset(X_test, y_test), batch_size=batch_size, collate_fn=collate)

    project_dir = Path(__file__).resolve().parent
    video_dir = project_dir / "mp_data"

    # get all actions 
    for subdir in sorted(video_dir.iterdir()):
        if subdir.is_dir():
            count = sum(1 for item in subdir.iterdir() if item.is_file())
            for v in range(count):
                actions.append(subdir.stem)

    actions = [re.sub(r'[\d_]+$','', action).strip() for action in actions]
    actions = [action.replace('7-seedSOUR', 'SOUR') for action in actions]
    actions = [action.replace('_',' ') for action in actions]

    label_map = {action: i for i, action, in enumerate(sorted(set(actions)))}

    X=[]
    y=[]

    
    files = sorted(video_dir.rglob("*.npy"))

    for i, file in enumerate(files):
        features = np.load(file)

        X.append(torch.tensor(features, dtype=torch.float32))
        y.append(label_map[actions[i]])

    lengths = [len(video) for video in X]
    X_train, X_test, lengths_train, lengths_test, y_train, y_test = train_test_split(
        X, lengths, y,
        test_size = 0.2,
        random_state = 42,
        # stratify = y
    )

    X_train = pad_sequence(X_train, batch_first = True, padding_value = 0)
    X_test = pad_sequence(X_test, batch_first = True, padding_value = 0)

    lengths_train = torch.tensor(lengths_train, dtype = torch.long)
    lengths_test = torch.tensor(lengths_test, dtype = torch.long)

    y_train = torch.tensor(y_train, dtype = torch.long)
    y_test = torch.tensor(y_test, dtype = torch.long)

    train_dataset = TensorDataset(X_train, lengths_train, y_train)
    test_dataset = TensorDataset(X_test, lengths_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size = 16, shuffle = False)
    test_loader = DataLoader(test_dataset, batch_size = 16, shuffle = False)
    
    writer = SummaryWriter("runs/asl_lstm")

    n_features = X_train.shape[2]
    model = SimpleLSTM(n_features, len(actions))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    # model_path = f'simple_model_{get_timestamp()}.pt'
    checkpoint_dir = project_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest_checkpoint.pth"
    best_model_path = checkpoint_dir / "best_model.pth"

    start_epoch = 1
    start_batch = 0 
    best_accuracy = 0.0

    total_loss = 0.0
    correct = 0
    count = 0

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

        start_epoch = checkpoint["epoch"]
        start_batch = checkpoint["batch"] + 1
        best_accuracy = checkpoint["best_accuracy"]

        total_loss = checkpoint["total_loss"]
        correct = checkpoint["correct"]
        count = checkpoint["count"]

        


    for epoch in range(start_epoch, epochs + 1):
        # Train: one pass over the training records
        model.train()
        if start_batch == 0:
            total_loss, correct, count = 0.0, 0, 0

        generator = torch.Generator()
        generator.manual_seed(42 + epoch)

        indices = torch.randperm(
            len(train_dataset),
            generator = generator
        ).tolist()

        train_loader = DataLoader(
            train_dataset,
            batch_size = batch_size,
            sampler = indices
        )

        for batch_idx, (x, lengths, y) in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < start_batch:
                continue
            logits = model(x, lengths)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)
            checkpoint = {
                "epoch" : epoch,
                "batch" : batch_idx,
                "model_state" : model.state_dict(),
                "optimizer_state" : optimizer.state_dict(),
                "best_accuracy" : best_accuracy,
                "total_loss" : total_loss,
                "correct" : correct,
                "count" : count
            }
            temp_path = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, checkpoint_path)
            temp_path.replace(checkpoint_path)

        train_loss = total_loss / count 
        train_acc = correct / count

        writer.add_scalar("Training Loss", train_loss, epoch)
        writer.add_scalar("Training Accuracy", train_acc, epoch)

        # Test: accuracy on records the model never trains on
        model.eval()
        test_correct, test_count = 0, 0
        with torch.no_grad():
            for x, lengths, y in test_loader:
                test_correct += (model(x, lengths).argmax(dim=1) == y).sum().item()
                test_count += len(y)
        test_accuracy = test_correct / test_count

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy

            torch.save({
                "model_state": model.state_dict(),
                "best_accuracy" : best_accuracy,
                "label_map" : label_map,
                "n_features" : n_features
            }, best_model_path)

        print(f'Epoch {epoch}: loss {total_loss / count:.4f}  accuracy {correct / count:.4f}  '
              f'test_accuracy {test_accuracy:.4f}', flush=True)

        start_epoch = epoch + 1
        start_batch = 0

        checkpoint = {
            "epoch" : start_epoch,
            "batch" : -1,
            "model_state" : model.state_dict(),
            "optimizer_state" : optimizer.state_dict(),
            "best_accuracy" : best_accuracy,
            "total_loss" : 0.0,
            "correct" : 0,
            "count" : 0
        }

        temp_path = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, checkpoint_path)
        temp_path.replace(checkpoint_path)
    writer.close()
    # print(f'Best test accuracy: {best_accuracy:.4f}, saved in {model_path}')


if __name__ == '__main__':
    train()
    # parser = argparse.ArgumentParser(description='Train SimpleLSTM on the records in DATA_PATH.')
    # parser.add_argument('--epochs', type=int, default=50)
    # parser.add_argument('--batch-size', type=int, default=32)
    # parser.add_argument('--lr', type=float, default=0.001)
    # args = parser.parse_args()
    # train(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)


