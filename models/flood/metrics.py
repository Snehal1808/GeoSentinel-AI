import torch

@torch.no_grad()
def binary_metrics(logits, targets, threshold=0.5, ignore_index=255):
    probs = torch.sigmoid(logits)
    preds = probs >= threshold
    valid = targets != ignore_index
    truth = targets >= 0.5
    preds = preds & valid
    truth = truth & valid
    tp = (preds & truth).sum().item()
    fp = (preds & ~truth & valid).sum().item()
    fn = (~preds & truth & valid).sum().item()
    tn = (~preds & ~truth & valid).sum().item()
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    return {"precision": precision, "recall": recall, "f1": f1,
            "iou": iou, "dice": dice, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
