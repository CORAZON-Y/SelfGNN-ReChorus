"""SelfGNN for ReChorus sequence ranking (SIGIR 2024, DOI 10.1145/3626772.3657716)."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel


class SelfGNN(SequentialModel):
    reader, runner = "SeqReader", "BaseRunner"
    extra_log_args = [
        "emb_size", "num_windows", "gnn_layers", "num_heads", "attn_layers",
        "edge_dropout", "sal_weight", "sal_hidden_size", "sal_pairs",
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=64)
        parser.add_argument("--num_windows", type=int, default=5)
        parser.add_argument("--gnn_layers", type=int, default=2)
        parser.add_argument("--num_heads", type=int, default=4)
        parser.add_argument("--attn_layers", type=int, default=2)
        parser.add_argument("--edge_dropout", type=float, default=0.2)
        parser.add_argument("--sal_weight", type=float, default=0.1)
        parser.add_argument("--sal_hidden_size", type=int, default=32)
        parser.add_argument("--sal_pairs", type=int, default=8)
        parser.add_argument("--graph_noise_path", help="Optional graph-only noise edges in TSV format.")
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.num_windows = args.num_windows
        self.gnn_layers = args.gnn_layers
        self.edge_dropout = args.edge_dropout
        self.sal_weight = args.sal_weight
        self.sal_pairs = args.sal_pairs
        self.width = args.emb_size * self.gnn_layers

        self.user_embeddings = nn.Parameter(torch.empty(self.num_windows * self.user_num, args.emb_size))
        self.item_embeddings = nn.Parameter(torch.empty(self.num_windows * self.item_num, args.emb_size))
        self.interval_gru = nn.GRU(self.width, self.width, batch_first=True)
        self.user_interval_attn = nn.MultiheadAttention(self.width, args.num_heads, batch_first=True)
        self.item_interval_attn = nn.MultiheadAttention(self.width, args.num_heads, batch_first=True)
        self.user_interval_norm = nn.LayerNorm(self.width)
        self.item_interval_norm = nn.LayerNorm(self.width)
        self.position = nn.Embedding(self.history_max, self.width)
        self.history_attention = nn.ModuleList([
            nn.MultiheadAttention(self.width, args.num_heads, batch_first=True)
            for _ in range(args.attn_layers)
        ])
        self.history_norm = nn.ModuleList([nn.LayerNorm(self.width) for _ in range(args.attn_layers)])
        self.sal_weight_net = nn.Sequential(
            nn.Linear(self.width, args.sal_hidden_size), nn.LeakyReLU(0.5),
            nn.Linear(args.sal_hidden_size, 1), nn.Sigmoid(),
        )
        self._sal_rng = torch.Generator().manual_seed(getattr(args, "random_seed", 0) + 1)
        self._eval_cache = None
        train = corpus.data_df["train"][["user_id", "item_id", "time"]]
        noise_path = getattr(args, "graph_noise_path", None)
        if noise_path:
            noise = pd.read_csv(noise_path, sep="\t", usecols=train.columns.tolist())
            train = pd.concat([train, noise], ignore_index=True)
        self._register_training_graph(train)
        nn.init.normal_(self.user_embeddings, std=0.01)
        nn.init.normal_(self.item_embeddings, std=0.01)
        nn.init.normal_(self.position.weight, std=0.01)

    def _register_training_graph(self, train):
        times = train.time.to_numpy(dtype=np.float64)
        bins = np.zeros(len(times), dtype=np.int64)
        if len(times) and times.max() > times.min():
            bins = ((times - times.min()) * self.num_windows / (times.max() - times.min())).astype(np.int64)
            bins = np.minimum(bins, self.num_windows - 1)
        triples = np.unique(np.column_stack([bins, train.user_id, train.item_id]), axis=0)
        windows, users, items = torch.from_numpy(triples.astype(np.int64)).unbind(1)
        self.register_buffer("edge_users", windows * self.user_num + users, persistent=False)
        self.register_buffer("edge_items", windows * self.item_num + items, persistent=False)
        counts = np.bincount(triples[:, 0].astype(np.int64), minlength=self.num_windows)
        self._edge_offsets = np.r_[0, counts.cumsum()].tolist()

    def _edges(self, window):
        start, stop = self._edge_offsets[window:window + 2]
        return (
            self.edge_users[start:stop] - window * self.user_num,
            self.edge_items[start:stop] - window * self.item_num,
        )

    def _graph_states(self):
        users, items = self.user_embeddings, self.item_embeddings
        edge_users, edge_items = self.edge_users, self.edge_items
        if self.training and self.edge_dropout:
            keep = torch.rand(edge_users.shape, device=edge_users.device).ge(self.edge_dropout)
            edge_users, edge_items = edge_users[keep], edge_items[keep]
        user_layers, item_layers = [], []
        for _ in range(self.gnn_layers):
            user_messages = torch.zeros_like(users).index_add(0, edge_users, items[edge_items])
            item_messages = torch.zeros_like(items).index_add(0, edge_items, users[edge_users])
            users = users + F.leaky_relu(user_messages, negative_slope=0.5)
            items = items + F.leaky_relu(item_messages, negative_slope=0.5)
            user_layers.append(users)
            item_layers.append(items)
        return (
            torch.cat(user_layers, dim=-1).reshape(self.num_windows, self.user_num, self.width),
            torch.cat(item_layers, dim=-1).reshape(self.num_windows, self.item_num, self.width),
        )

    def _interval_encode(self, states, ids, attention, normalization):
        sequences = states[:, ids, :].transpose(0, 1)
        recurrent, _ = self.interval_gru(sequences)
        normalized = normalization(recurrent)
        attended, _ = attention(normalized, normalized, normalized, need_weights=False)
        return attended.sum(dim=1)

    def _user_vectors(self, states, ids):
        return self._interval_encode(states, ids, self.user_interval_attn, self.user_interval_norm)

    def _item_vectors(self, states, ids):
        return self._interval_encode(states, ids, self.item_interval_attn, self.item_interval_norm)

    def _history_vectors(self, history, item_vectors):
        mask = history.ne(0)
        positions = torch.arange(history.shape[1], device=history.device)
        sequence = (item_vectors + self.position(positions)) * mask.unsqueeze(-1)
        # Avoid an all-masked attention row if an empty history is passed.
        ignore = ~mask & (positions.ne(0) | mask.any(dim=1, keepdim=True))
        for attention, normalization in zip(self.history_attention, self.history_norm):
            normalized = normalization(sequence)
            signals, _ = attention(
                normalized, normalized, normalized, key_padding_mask=ignore, need_weights=False
            )
            sequence = sequence + F.leaky_relu(signals, negative_slope=0.5)
        return (sequence * mask.unsqueeze(-1)).sum(dim=1)

    def _sample_sal_pairs(self):
        pairs = []
        for window in range(self.num_windows):
            start, stop = self._edge_offsets[window:window + 2]
            size = stop - start
            if size < 2:
                continue
            first = torch.randint(size, (self.sal_pairs,), generator=self._sal_rng)
            second = torch.randint(size - 1, (self.sal_pairs,), generator=self._sal_rng)
            second += second.ge(first)
            pairs.append(torch.stack([first, second], dim=1) + start)
        if not pairs:
            return torch.empty((0, 2), device=self.edge_users.device, dtype=torch.long)
        return torch.cat(pairs).to(self.edge_users.device)

    def _sal_loss(self, short_user, short_item, long_user, long_item):
        short_scores = F.leaky_relu(short_user * short_item, negative_slope=0.5).sum(dim=-1)
        long_scores = F.leaky_relu(long_user * long_item, negative_slope=0.5).sum(dim=-1).detach()
        weights = self.sal_weight_net(short_user + long_user + short_user * long_user).squeeze(-1)
        weighted = weights * long_scores
        change_long = weighted[:, 0] - weighted[:, 1]
        change_short = short_scores[:, 0] - short_scores[:, 1]
        return F.relu(1.0 - change_long * change_short).mean()

    def forward(self, feed_dict):
        if not self.training and not torch.is_grad_enabled():
            return self.inference(feed_dict)

        users = feed_dict["user_id"]
        candidates = feed_dict["item_id"]
        history = feed_dict["history_items"]
        user_states, item_states = self._graph_states()
        sal_pairs = self._sample_sal_pairs() if self.training and self.sal_weight and self.sal_pairs else None
        sal_edges = users.new_empty((0, 2)) if sal_pairs is None else sal_pairs
        packed_users = self.edge_users[sal_edges]
        packed_items = self.edge_items[sal_edges]
        sal_users = packed_users.remainder(self.user_num)
        sal_items = packed_items.remainder(self.item_num)

        user_ids, user_lookup = torch.cat([users, sal_users.flatten()]).unique(return_inverse=True)
        item_ids, item_lookup = torch.cat([
            candidates.flatten(), history.flatten(), sal_items.flatten()
        ]).unique(return_inverse=True)
        long_users = self._user_vectors(user_states, user_ids)[user_lookup]
        long_items = self._item_vectors(item_states, item_ids)[item_lookup]
        batch_users = long_users[:users.numel()]
        batch_candidates = long_items[:candidates.numel()].reshape(*candidates.shape, self.width)
        history_stop = candidates.numel() + history.numel()
        batch_history = long_items[candidates.numel():history_stop].reshape(*history.shape, self.width)
        preference = batch_users + self._history_vectors(history, batch_history)
        prediction = (preference.unsqueeze(1) * batch_candidates).sum(dim=-1)
        output = {"prediction": prediction}
        if sal_edges.numel():
            short_users = user_states.flatten(0, 1)[packed_users]
            short_items = item_states.flatten(0, 1)[packed_items]
            output["sal_loss"] = self._sal_loss(
                short_users, short_items,
                long_users[users.numel():].reshape(*sal_edges.shape, self.width),
                long_items[history_stop:].reshape(*sal_edges.shape, self.width),
            )
        return output

    @torch.no_grad()
    def inference(self, feed_dict):
        if self._eval_cache is None:
            user_states, item_states = self._graph_states()
            device = user_states.device
            users = torch.arange(self.user_num, device=device)
            items = torch.arange(self.item_num, device=device)
            self._eval_cache = (
                torch.cat([self._user_vectors(user_states, chunk) for chunk in users.split(2048)]),
                torch.cat([self._item_vectors(item_states, chunk) for chunk in items.split(2048)]),
            )
        users, items = self._eval_cache
        history = feed_dict["history_items"]
        preference = users[feed_dict["user_id"]] + self._history_vectors(history, items[history])
        prediction = (preference.unsqueeze(1) * items[feed_dict["item_id"]]).sum(dim=-1)
        return {"prediction": prediction}

    def loss(self, out_dict):
        scores = out_dict["prediction"]
        ranking_loss = F.relu(1.0 - scores[:, :1] + scores[:, 1:]).mean()
        if "sal_loss" in out_dict:
            ranking_loss = ranking_loss + self.sal_weight * out_dict["sal_loss"]
        return ranking_loss

    def train(self, mode=True):
        if mode:
            self._eval_cache = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._eval_cache = None
        return super().load_state_dict(*args, **kwargs)
