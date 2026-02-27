import torch.nn.utils.prune as prune

def apply_pruning(layer, amount):
    prune.l1_unstructured(layer, name='weight', amount=amount)
