"""Motion-conditioned detection-to-history cross-attention and supervised training."""

import numpy as np

from ..datasets.common import digest_file
from ..tracking import ASSOCIATION_FEATURE_NAMES
from ..tracking.temporal import TOKEN_METADATA
from .training import run_epochs, seed_training


def build_temporal(torch, geometry, dimension, hidden, heads, *, contextual=False):
    if min(dimension, heads) < 1 or hidden < 4 or hidden % heads:
        raise ValueError("Temporal association dimensions must be positive and the hidden width divisible by heads")
    nn = torch.nn

    class TemporalAssociation(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(dimension + geometry, hidden)
            self.token = nn.Linear(dimension + TOKEN_METADATA, hidden)
            self.null = nn.Parameter(torch.zeros(1, 1, hidden))
            self.contextual = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, batch_first=True) if contextual else None
            self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(hidden * 2 + geometry),
                                      nn.Linear(hidden * 2 + geometry, hidden), nn.GELU(), nn.Linear(hidden, 1))

        def forward(self, x, query, history, valid):
            q = self.query(torch.cat((query, x), dim=-1)).unsqueeze(1)
            memory = torch.cat((self.null.expand(len(x), -1, -1), self.token(history)), dim=1)
            valid = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
            if self.contextual is not None:
                memory = self.contextual(memory, src_key_padding_mask=~valid)
            context, _ = self.attention(q, memory, memory, key_padding_mask=~valid, need_weights=False)
            features = torch.cat((q.squeeze(1), context.squeeze(1), x), dim=-1)
            return self.head(features).squeeze(-1)

    return TemporalAssociation()


def dataset(path, split):
    from .association import read_candidate_data

    vectors, targets, meta = read_candidate_data(path, split)
    with np.load(path, allow_pickle=False) as bundle:
        if not {"query", "history", "valid"} <= set(bundle.files):
            raise ValueError("Mine temporal candidates with --temporal-slots")
        query, history, valid = (bundle[key] for key in ("query", "history", "valid"))
    if (query.ndim != 2 or query.shape[0] != len(vectors) or history.ndim != 3
            or not 1 <= history.shape[1] <= 16 or history.shape[0] != len(vectors)
            or history.shape[-1] != query.shape[-1] + TOKEN_METADATA
            or valid.shape != history.shape[:2] or valid.dtype != np.bool_
            or not np.isfinite(query).all() or not np.isfinite(history).all()
            or not valid.any() or not meta.get("split_policy_sha256")):
        raise ValueError("Invalid temporal token dimensions, visual evidence or split policy")
    arrays = (vectors, query.astype(np.float32), history.astype(np.float32), valid, targets)
    return arrays, meta


def train_temporal(args):
    if args.batch_size < 2:
        raise ValueError("Temporal association requires batch size at least two")
    torch = seed_training(args.seed, args.deterministic)
    arrays, meta = dataset(args.input, "train")
    slots, dimension = arrays[2].shape[1], arrays[1].shape[-1]
    architecture = "temporal-transformer" if args.contextual else "temporal-cross-attention"
    state = {"kind": "association", "schema_version": 1, "architecture": architecture,
             "hidden": args.hidden, "heads": args.heads, "slots": slots, "embedding_dimension": dimension,
             "data_sha256": digest_file(args.input)["sha256"], **meta,
             "training_protocol": {"seed": args.seed, "lr": args.lr, "deterministic": args.deterministic}}
    model = build_temporal(torch, len(ASSOCIATION_FEATURE_NAMES), dimension, args.hidden, args.heads,
                           contextual=args.contextual)
    tensors = torch.utils.data.TensorDataset(*(torch.from_numpy(array) for array in arrays))
    positive_weight = (len(arrays[-1]) - arrays[-1].sum()) / arrays[-1].sum()

    def batches(epoch, device):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        return torch.utils.data.DataLoader(tensors, batch_size=args.batch_size, shuffle=True, generator=generator,
                                           pin_memory=device.type == "cuda")

    def objective(net, batch, device):
        *inputs, labels = (value.to(device, non_blocking=True) for value in batch)
        logits = net(*inputs).float()
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=logits.new_tensor(float(positive_weight)),
        )

    return run_epochs(torch, model, args, state, batches, objective)
