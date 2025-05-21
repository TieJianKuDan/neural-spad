#!/usr/bin/env python
# coding: utf-8

import torch
from tqdm import tqdm
import numpy as np
import os

def train_one_epoch(model, loader, criterion, optimizer, device, task_handler, spadEncoder, epoch=None, total_epochs=None):
    model.train()
    running_loss = 0.0
    correct = total = 0

    desc = f"Epoch {epoch}/{total_epochs}" if epoch and total_epochs else "Training"
    pbar = tqdm(loader, desc=desc, leave=False)
    
    for inputs, groundTrues in pbar:

        inputs, groundTrues = inputs.to(device), groundTrues.to(device)
        encoded_inputs = spadEncoder.encode(inputs) if spadEncoder else inputs

        optimizer.zero_grad()
        outputs = model(encoded_inputs)
        loss = criterion(outputs, groundTrues)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += task_handler.compute_metrics(outputs, groundTrues)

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

            encoded_inputs = spadEncoder.encode(inputs) if spadEncoder else inputs

            outputs = model(encoded_inputs)
            loss = criterion(outputs, groundTrues)

            running_loss += loss.item() * inputs.size(0)
            correct += task_handler.compute_metrics(outputs, groundTrues)

            total += groundTrues.size(0)

    return running_loss/total, correct/total
