"""Motion-conditioned detection-to-history cross-attention and supervised training."""

from math import isfinite

import numpy as np

from ..datasets.common import digest_file
from ..tracking import ASSOCIATION_FEATURE_NAMES
from ..tracking.temporal import TOKEN_METADATA
from .competition import GROUP_FORMAT, competition_groups, component_batches, ranking_loss, validate_groups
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

    vectors, targets, meta = read_candidate_data(path, split, formal=True)
    with np.load(path, allow_pickle=False) as bundle:
        if not {"query", "history", "valid", "group_keys", "rank_trusted", "component"} <= set(bundle.files):
            raise ValueError("Mine current grouped temporal candidates with --temporal-slots")
        query, history, valid = (bundle[key] for key in ("query", "history", "valid"))
        keys, trusted, component = (bundle[key] for key in ("group_keys", "rank_trusted", "component"))
    if (query.ndim != 2 or query.shape[0] != len(vectors) or history.ndim != 3
            or not 1 <= history.shape[1] <= 16 or history.shape[0] != len(vectors)
            or history.shape[-1] != query.shape[-1] + TOKEN_METADATA
            or valid.shape != history.shape[:2] or valid.dtype != np.bool_
            or not np.isfinite(query).all() or not np.isfinite(history).all()
            or query.shape[-1] < 1 or history.shape[1] != meta["input_contract"]["slots"]
            or not valid.any()):
        raise ValueError("Invalid temporal token dimensions, visual evidence or split policy")
    mining = meta["input_contract"]["mining"]
    components = validate_groups(keys, component, trusted, targets, meta["sequences"])
    audit = meta.get("audit", {})
    if (mining["sampling"] != GROUP_FORMAT or len(targets) != audit.get("edges_retained")
            or len(components) != audit.get("components_retained") or audit.get("partial_components_retained") != 0
            or len(targets) > mining["edge_capacity"] or max(map(len, components)) > mining["component_edge_limit"]):
        raise ValueError("Invalid complete component sampling record")
    arrays = (vectors, query.astype(np.float32), history.astype(np.float32), valid, targets)
    return arrays, meta, (keys, trusted, components)


def temporal_objective(torch, logits, labels, positive_weight, groups, weight, margin, temperature):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=logits.new_tensor(float(positive_weight)),
    )
    if weight == 0:
        return bce
    return bce + weight * ranking_loss(torch, logits, groups, margin, temperature)


def train_temporal(args):
    if args.batch_size < 2 or not all(isfinite(value) for value in
                                      (args.ranking_weight, args.ranking_margin, args.ranking_temperature)):
        raise ValueError("Temporal association requires batch size >=2 and finite ranking controls")
    if args.ranking_weight < 0 or args.ranking_margin < 0 or args.ranking_temperature <= 0:
        raise ValueError("Require nonnegative ranking weight/margin and positive temperature")
    arrays, meta, grouping = dataset(args.input, "train")
    keys, trusted, components = grouping
    component_batches(components, args.batch_size, args.seed)
    if args.ranking_weight and not any(competition_groups(keys, trusted, arrays[-1])):
        raise ValueError("Ranking requires at least one complete trusted competition group")
    torch = seed_training(args.seed, args.deterministic)
    slots, dimension = arrays[2].shape[1], arrays[1].shape[-1]
    architecture = "temporal-transformer" if args.contextual else "temporal-cross-attention"
    positives = int(np.count_nonzero(arrays[-1] == 1))
    negatives = int(len(arrays[-1]) - positives)
    positive_weight = negatives / positives
    data_sha = digest_file(args.input)["sha256"]
    has_aux = bool(args.ranking_weight)
    objective_name = "bidirectional-competition-v1" if args.ranking_weight else "weighted-bce-v1"
    state = {"kind": "association", "schema_version": 1, "architecture": architecture,
             "hidden": args.hidden, "heads": args.heads, "slots": slots, "embedding_dimension": dimension,
             "data_sha256": data_sha, **meta,
             "training_objective": objective_name,
             "calibration_metadata": {
                 "positive_weight": float(positive_weight),
                 "positive_pairs": positives,
                 "negative_pairs": negatives,
                 "training_objective": objective_name,
                 "training_data_sha256": data_sha,
                 "has_auxiliary_losses": has_aux,
                 "exact_posterior_guarantee": not has_aux,
                 "source": "checkpoint_metadata",
             },
             "training_protocol": {
                 "seed": args.seed, "lr": args.lr, "deterministic": args.deterministic,
                 "batch_size": args.batch_size, "accumulate": args.accumulate,
                 "nominal_effective_batch": args.batch_size * args.accumulate,
                 "sampling": GROUP_FORMAT, "ranking_weight": args.ranking_weight,
                 "ranking_margin": args.ranking_margin, "ranking_temperature": args.ranking_temperature,
             }}
    model = build_temporal(torch, len(ASSOCIATION_FEATURE_NAMES), dimension, args.hidden, args.heads,
                           contextual=args.contextual)
    tensors = torch.utils.data.TensorDataset(torch.arange(len(keys)), *(torch.from_numpy(array) for array in arrays))

    def batches(epoch, device):
        batches_by_component = component_batches(components, args.batch_size, args.seed + epoch)
        loader = torch.utils.data.DataLoader(tensors, batch_sampler=batches_by_component,
                                             generator=torch.Generator().manual_seed(args.seed + epoch),
                                             pin_memory=device.type == "cuda")
        loader.effective_examples = [
            sum(map(len, batches_by_component[start:start + args.accumulate]))
            for start in range(0, len(batches_by_component), args.accumulate)
        ]
        return loader

    def objective(net, batch, device):
        indices = batch[0].numpy()
        *inputs, labels = (value.to(device, non_blocking=True) for value in batch[1:])
        logits = net(*inputs).float()
        groups = competition_groups(keys[indices], trusted[indices], arrays[-1][indices]) if args.ranking_weight else None
        return temporal_objective(
            torch, logits, labels, positive_weight, groups,
            args.ranking_weight, args.ranking_margin, args.ranking_temperature,
        )

    return run_epochs(torch, model, args, state, batches, objective)
