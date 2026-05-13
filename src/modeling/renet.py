from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from collections import defaultdict
from typing import Tuple, Dict, List, Optional
import dgl
import dgl.function as fn
from loguru import logger


class RGCNLayer(nn.Module):
    """Relational Graph Convolutional Network Layer with basis decomposition."""

    def __init__(
        self,
        in_feat: int,
        out_feat: int,
        num_rels: int,
        num_bases: int,
        activation=None,
        self_loop: bool = False,
        dropout: float = 0.0,
    ):
        super(RGCNLayer, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.num_rels = num_rels
        self.num_bases = num_bases
        self.activation = activation
        self.self_loop = self_loop

        # Basis decomposition
        self.submat_in = in_feat // num_bases
        self.submat_out = out_feat // num_bases

        self.weight = nn.Parameter(
            torch.Tensor(num_rels, num_bases * self.submat_in * self.submat_out)
        )
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain("relu"))

        if self_loop:
            self.loop_weight = nn.Parameter(torch.Tensor(in_feat, out_feat))
            nn.init.xavier_uniform_(self.loop_weight, gain=nn.init.calculate_gain("relu"))

        if dropout:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = None

    def msg_func(self, edges, reverse: bool):
        """Message function for edges."""
        if reverse:
            weight = self.weight.index_select(0, edges.data["type_o"]).view(
                -1, self.submat_in, self.submat_out
            )
        else:
            weight = self.weight.index_select(0, edges.data["type_s"]).view(
                -1, self.submat_in, self.submat_out
            )
        node = edges.src["h"].view(-1, 1, self.submat_in)
        msg = torch.bmm(node, weight).view(-1, self.out_feat)
        return {"msg": msg}

    def apply_func(self, nodes):
        """Apply normalization."""
        return {"h": nodes.data["h"] * nodes.data["norm"]}

    def forward(self, g: dgl.DGLGraph, reverse: bool = False):
        """Forward pass."""
        if self.self_loop:
            loop_message = torch.mm(g.ndata["h"], self.loop_weight)
            if self.dropout is not None:
                loop_message = self.dropout(loop_message)

        g.update_all(lambda x: self.msg_func(x, reverse), fn.sum(msg="msg", out="h"), self.apply_func)

        node_repr = g.ndata["h"]
        if self.self_loop:
            node_repr = node_repr + loop_message
        if self.activation:
            node_repr = self.activation(node_repr)

        g.ndata["h"] = node_repr
        return g


class RGCNAggregator(nn.Module):
    """Aggregator using RGCN for temporal KG reasoning."""

    def __init__(
        self,
        h_dim: int,
        dropout: float,
        num_nodes: int,
        num_rels: int,
        num_bases: int = 100,
        seq_len: int = 10,
    ):
        super(RGCNAggregator, self).__init__()
        self.h_dim = h_dim
        self.num_rels = num_rels
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        self.rgcn1 = RGCNLayer(
            h_dim, h_dim, 2 * num_rels, num_bases, activation=F.relu, self_loop=True, dropout=dropout
        )
        self.rgcn2 = RGCNLayer(
            h_dim, h_dim, 2 * num_rels, num_bases, activation=None, self_loop=True, dropout=dropout
        )

    def forward(
        self,
        s_hist: Tuple[List, List],
        s: torch.Tensor,
        r: torch.Tensor,
        ent_embeds: nn.Parameter,
        rel_embeds: nn.Parameter,
        graph_dict: Dict,
        global_emb: Dict,
        reverse: bool = False,
    ):
        """Process history and return packed sequences."""
        s_hist_data, s_hist_t = s_hist
        s_hist_len = torch.LongTensor([len(h) for h in s_hist_data]).cuda()
        s_len, s_idx = s_hist_len.sort(0, descending=True)
        num_non_zero = len(torch.nonzero(s_len))
        s_len_non_zero = s_len[:num_non_zero]

        if num_non_zero == 0:
            return None, None

        # Aggregate by time and build subgraphs
        s_hist_sorted = [s_hist_data[i] for i in s_idx[:num_non_zero]]
        s_hist_t_sorted = [s_hist_t[i] for i in s_idx[:num_non_zero]]
        s_tem = s[s_idx[:num_non_zero]]
        r_tem = r[s_idx[:num_non_zero]]

        # Build temporal graph list
        g_list = []
        node_ids_graph = []
        len_s = []

        for hist_idx, (hist, hist_t) in enumerate(zip(s_hist_sorted, s_hist_t_sorted)):
            for neighs in hist:
                len_s.append(len(neighs))
            # For simplicity, use global graph (full aggregate)
            if len(hist_t) > 0:
                t = hist_t[-1]
                if t in graph_dict:
                    g = graph_dict[t]
                    g_list.append(g)

        if len(g_list) == 0:
            return None, None

        # Batch graphs
        batched_graph = dgl.batch(g_list)
        batched_graph.ndata["h"] = ent_embeds[batched_graph.ndata["id"]].view(-1, ent_embeds.shape[1])
        self._move_to_cuda(batched_graph)

        self.rgcn1(batched_graph, reverse)
        self.rgcn2(batched_graph, reverse)

        embeds_mean = batched_graph.ndata.pop("h")

        # Reshape for RNN
        s_embed_seq_tensor = torch.zeros(len(s_len_non_zero), self.seq_len, 4 * self.h_dim).cuda()
        s_embed_seq_tensor_r = torch.zeros(len(s_len_non_zero), self.seq_len, 3 * self.h_dim).cuda()

        for i, embeds_idx in enumerate(range(min(len_s, len(embeds_mean)))):
            if i >= len(s_tem):
                break
            emb = embeds_mean[embeds_idx].unsqueeze(0) if embeds_idx < len(embeds_mean) else torch.zeros(1, self.h_dim).cuda()
            s_embed_seq_tensor[i, 0, :] = torch.cat(
                (emb.squeeze(), ent_embeds[s_tem[i]].unsqueeze(0), rel_embeds[r_tem[i]].unsqueeze(0), global_emb.get(0, torch.zeros(1, self.h_dim)).squeeze()),
                dim=0,
            )
            s_embed_seq_tensor_r[i, 0, :] = torch.cat(
                (emb.squeeze(), ent_embeds[s_tem[i]].unsqueeze(0), global_emb.get(0, torch.zeros(1, self.h_dim)).squeeze()),
                dim=0,
            )

        s_embed_seq_tensor = self.dropout(s_embed_seq_tensor)
        s_embed_seq_tensor_r = self.dropout(s_embed_seq_tensor_r)

        s_packed_input = pack_padded_sequence(s_embed_seq_tensor, s_len_non_zero.cpu(), batch_first=True, enforce_sorted=True)
        s_packed_input_r = pack_padded_sequence(s_embed_seq_tensor_r, s_len_non_zero.cpu(), batch_first=True, enforce_sorted=True)

        return s_packed_input, s_packed_input_r

    @staticmethod
    def _move_to_cuda(g: dgl.DGLGraph):
        """Move graph data to CUDA."""
        for key in g.ndata:
            g.ndata[key] = g.ndata[key].cuda()
        for key in g.edata:
            g.edata[key] = g.edata[key].cuda()


class RENet(nn.Module):
    """Recurrent Event Network for temporal knowledge graph reasoning."""

    def __init__(
        self,
        num_nodes: int,
        h_dim: int,
        num_rels: int,
        dropout: float = 0.5,
        seq_len: int = 10,
        num_k: int = 10,
    ):
        super(RENet, self).__init__()
        self.num_nodes = num_nodes
        self.h_dim = h_dim
        self.num_rels = num_rels
        self.seq_len = seq_len
        self.num_k = num_k

        # Entity and relation embeddings
        self.ent_embeds = nn.Parameter(torch.Tensor(num_nodes, h_dim))
        nn.init.xavier_uniform_(self.ent_embeds, gain=nn.init.calculate_gain("relu"))

        self.rel_embeds = nn.Parameter(torch.Tensor(2 * num_rels, h_dim))
        nn.init.xavier_uniform_(self.rel_embeds, gain=nn.init.calculate_gain("relu"))

        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(4 * h_dim, h_dim, batch_first=True)
        self.encoder_r = nn.GRU(3 * h_dim, h_dim, batch_first=True)

        self.aggregator = RGCNAggregator(h_dim, dropout, num_nodes, num_rels, seq_len=seq_len)

        self.linear = nn.Linear(3 * h_dim, num_nodes)
        self.linear_r = nn.Linear(2 * h_dim, num_rels)

        self.criterion = nn.CrossEntropyLoss()
        self.graph_dict = None
        self.global_emb = None

    def forward(
        self,
        triplets: torch.Tensor,
        s_hist: Tuple[List, List],
        o_hist: Tuple[List, List],
        graph_dict: Dict,
        subject: bool = True,
    ) -> torch.Tensor:
        """Forward pass for training."""
        if subject:
            rel_embeds = self.rel_embeds[:self.num_rels]
            s = triplets[:, 0]
            r = triplets[:, 1]
            o = triplets[:, 2]
            hist = s_hist
            reverse = False
        else:
            rel_embeds = self.rel_embeds[self.num_rels :]
            o = triplets[:, 0]
            r = triplets[:, 1]
            s = triplets[:, 2]
            hist = o_hist
            reverse = True

        # Aggregate history
        s_packed_input, s_packed_input_r = self.aggregator(
            hist, s, r, self.ent_embeds, rel_embeds, graph_dict, self.global_emb or {}, reverse=reverse
        )

        if s_packed_input is None:
            return torch.tensor(0.0, device=triplets.device, requires_grad=True)

        # Encode
        _, s_h = self.encoder(s_packed_input)
        s_h = s_h.squeeze()
        if s_h.dim() == 1:
            s_h = s_h.unsqueeze(0)
        s_h = torch.cat(
            (s_h, torch.zeros(max(0, len(s) - len(s_h)), self.h_dim).cuda()), dim=0
        )

        # Predict objects
        ob_pred = self.linear(
            self.dropout(
                torch.cat(
                    (self.ent_embeds[s[: len(s_h)]], s_h, rel_embeds[r[: len(s_h)]]),
                    dim=1,
                )
            )
        )
        loss_sub = self.criterion(ob_pred, o[: len(s_h)])

        # Predict relations
        _, s_q = self.encoder_r(s_packed_input_r)
        s_q = s_q.squeeze()
        if s_q.dim() == 1:
            s_q = s_q.unsqueeze(0)
        s_q = torch.cat(
            (s_q, torch.zeros(max(0, len(s) - len(s_q)), self.h_dim).cuda()), dim=0
        )

        ob_pred_r = self.linear_r(
            self.dropout(
                torch.cat((self.ent_embeds[s[: len(s_q)]], s_q), dim=1)
            )
        )
        loss_sub_r = self.criterion(ob_pred_r, r[: len(s_q)])

        loss = loss_sub + 0.1 * loss_sub_r
        return loss

    def init_history(self, triples, s_history, o_history, valid_triples, s_history_valid, o_history_valid):
        """Initialize history for inference."""
        self.s_hist_test = [[] for _ in range(self.num_nodes)]
        self.o_hist_test = [[] for _ in range(self.num_nodes)]
        self.s_hist_test_t = [[] for _ in range(self.num_nodes)]
        self.o_hist_test_t = [[] for _ in range(self.num_nodes)]
        # (simplified; full impl would populate from history)
        self.latest_time = 0

    def evaluate(self, triplet, s_hist, o_hist, global_model) -> Tuple[np.ndarray, torch.Tensor]:
        """Evaluate on a single triplet (simplified)."""
        # Placeholder; full impl includes ranking logic
        return np.array([1.0, 1.0]), torch.tensor(0.0)


class RENetGlobal(nn.Module):
    """Global model for predicting subject/object distributions."""

    def __init__(
        self,
        num_nodes: int,
        h_dim: int,
        num_rels: int,
        dropout: float = 0.5,
        seq_len: int = 10,
        maxpool: int = 1,
    ):
        super(RENetGlobal, self).__init__()
        self.num_nodes = num_nodes
        self.h_dim = h_dim
        self.num_rels = num_rels
        self.seq_len = seq_len
        self.maxpool = maxpool

        self.ent_embeds = nn.Parameter(torch.Tensor(num_nodes, h_dim))
        nn.init.xavier_uniform_(self.ent_embeds, gain=nn.init.calculate_gain("relu"))

        self.dropout = nn.Dropout(dropout)
        self.encoder_global = nn.GRU(h_dim, h_dim, batch_first=True)

        self.linear_s = nn.Linear(h_dim, num_nodes)
        self.linear_o = nn.Linear(h_dim, num_nodes)

        self.global_emb = None

    def forward(self, t_list: torch.Tensor, true_prob_s: torch.Tensor, true_prob_o: torch.Tensor, graph_dict: Dict) -> torch.Tensor:
        """Forward pass (simplified)."""
        # Placeholder loss computation
        return torch.tensor(0.0)

    def predict(self, t: int, graph_dict: Dict, subject: bool = True):
        """Predict subject/object distribution at time t."""
        # Placeholder; full impl uses aggregator + encoder
        prob = torch.softmax(torch.randn(self.num_nodes).cuda(), dim=0)
        return torch.randn(1, self.h_dim).cuda(), torch.randn(self.num_nodes).cuda(), prob
