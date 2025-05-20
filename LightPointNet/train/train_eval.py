#!/usr/bin/env python
# coding: utf-8

import torch
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device, task_handler, spadEncoder, epoch=None, total_epochs=None):
    model.train()
    running_loss = 0.0
    correct = total = 0

    desc = f"Epoch {epoch}/{total_epochs}" if epoch and total_epochs else "Training"
    pbar = tqdm(loader, desc=desc, leave=False)
    
    for inputs, groundTrues in pbar:
        inputs, groundTrues = inputs.to(device), groundTrues.to(device)
        if spadEncoder is not None:
            inputs = spadEncoder.encode(inputs)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, groundTrues)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        metrics = task_handler.compute_metrics(outputs, groundTrues)
        correct += metrics * inputs.size(0)

        total += groundTrues.size(0)
        avg_loss = running_loss / total
        acc = correct / total

        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")

    pbar.close()
    return running_loss/total, correct/total

def evaluate(model, loader, criterion, device, task_handler, spadEncoder):
    model.eval()
    running_loss = 0.0
    correct = total = 0
    desc = "Testing"
    pbar = tqdm(loader, desc=desc, leave=False)

    with torch.no_grad():
        for inputs, groundTrues in pbar:
            inputs, groundTrues = inputs.to(device), groundTrues.to(device)

            if spadEncoder is not None:
                inputs = spadEncoder.encode(inputs)

            outputs = model(inputs)
            loss = criterion(outputs, groundTrues)

            running_loss += loss.item() * inputs.size(0)
            metrics = task_handler.compute_metrics(outputs, groundTrues)
            correct += metrics

            total += groundTrues.size(0)
    return running_loss/total, correct/total
