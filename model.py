"""HIB-Syn model: adaptive modality IB, weighted fusion, VIB, and Transformer."""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor: return self.network(features)


class AtomEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(size, hidden_dim) for size in (119, 11, 11, 9, 9, 2, 4)])

    def forward(self, values: torch.Tensor) -> torch.Tensor: return sum(embedding(values[:, i]) for i, embedding in enumerate(self.embeddings))


class BondEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(size, hidden_dim) for size in (5, 7, 2, 2)])

    def forward(self, values: torch.Tensor) -> torch.Tensor: return sum(embedding(values[:, i]) for i, embedding in enumerate(self.embeddings))


class MolecularGraphEncoder(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.atom_encoder, self.bond_encoder = AtomEncoder(hidden_dim), BondEncoder(hidden_dim)
        self.layers = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * hidden_dim, hidden_dim)), edge_dim=hidden_dim) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])

    def forward(self, graph: Batch) -> torch.Tensor:
        nodes, edges = self.atom_encoder(graph.x), self.bond_encoder(graph.edge_attr)
        for convolution, norm in zip(self.layers, self.norms): nodes = norm(nodes + F.gelu(convolution(nodes, graph.edge_index, edges)))
        return global_mean_pool(nodes, graph.batch)


class AdaptiveIBFusion(nn.Module):
    """Estimate cross-modal redundancy, apply Concrete gates, and learn fusion weights."""

    def __init__(self, modalities: List[str], hidden_dim: int, temperature: float, gate_prior: float, redundancy_weight: float, dropout: float):
        super().__init__()
        self.modalities, self.temperature, self.gate_prior, self.redundancy_weight = modalities, temperature, gate_prior, redundancy_weight
        self.redundancy = nn.ModuleDict({name: nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)) for name in modalities})
        self.gates = nn.ModuleDict({name: nn.Sequential(nn.Linear(hidden_dim + 1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)) for name in modalities})
        self.scores = nn.ModuleDict({name: nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1)) for name in modalities})

    def _concrete(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.training: return logits.sigmoid()
        uniform = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
        return torch.sigmoid((logits + torch.log(uniform) - torch.log1p(-uniform)) / self.temperature)

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        compressed, probabilities, redundancies, losses = [], [], [], []
        for name in self.modalities:
            current = features[name]
            others = [features[other] for other in self.modalities if other != name]
            context = torch.stack(others).mean(0) if others else torch.zeros_like(current)
            redundancy = self.redundancy[name](torch.cat((current, context, current * context, (current - context).abs()), dim=-1)).sigmoid()
            logits = self.gates[name](torch.cat((current, redundancy), dim=-1)); probability = logits.sigmoid().clamp(1e-6, 1.0 - 1e-6)
            gate = self._concrete(logits); compressed.append(gate * current); probabilities.append(probability.mean(-1)); redundancies.append(redundancy.squeeze(-1))
            prior = torch.as_tensor(self.gate_prior, device=current.device).clamp(1e-6, 1.0 - 1e-6)
            gate_kl = probability * torch.log(probability / prior) + (1.0 - probability) * torch.log((1.0 - probability) / (1.0 - prior))
            cosine_target = (F.cosine_similarity(current, context, dim=-1).detach() + 1.0) * 0.5 if others else torch.zeros(current.size(0), device=current.device)
            estimate_loss = F.mse_loss(redundancy.squeeze(-1), cosine_target)
            retention_loss = F.mse_loss(probability.mean(-1), 1.0 - redundancy.squeeze(-1).detach())
            losses.append(gate_kl.mean() + self.redundancy_weight * (estimate_loss + retention_loss))
        score = torch.cat([self.scores[name](value) for name, value in zip(self.modalities, compressed)], dim=1)
        alpha = score.softmax(dim=1); fused = sum(alpha[:, i:i + 1] * value for i, value in enumerate(compressed))
        diagnostics = {"alpha": alpha, "gate_probability": torch.stack(probabilities, dim=1), "redundancy": torch.stack(redundancies, dim=1)}
        return fused, torch.stack(losses).mean(), diagnostics


class VariationalBottleneck(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int):
        super().__init__(); self.mu, self.logvar = nn.Linear(hidden_dim, latent_dim), nn.Linear(hidden_dim, latent_dim)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.mu(features), self.logvar(features).clamp(-10.0, 10.0)
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
        return latent, kl


class EntityEncoder(nn.Module):
    def __init__(self, modality_dims: Dict[str, int], hidden_dim: int, latent_dim: int, graph_layers: int, dropout: float, temperature: float, gate_prior: float, redundancy_weight: float):
        super().__init__()
        self.modalities = list(modality_dims)
        self.encoders = nn.ModuleDict({name: MLPEncoder(size, hidden_dim, dropout) for name, size in modality_dims.items() if name != "graph"})
        self.graph_encoder = MolecularGraphEncoder(hidden_dim, graph_layers, dropout) if "graph" in modality_dims else None
        self.fusion = AdaptiveIBFusion(self.modalities, hidden_dim, temperature, gate_prior, redundancy_weight, dropout)
        self.bottleneck = VariationalBottleneck(hidden_dim, latent_dim)

    def forward(self, inputs: Dict[str, Union[torch.Tensor, Batch]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        encoded = {name: self.graph_encoder(inputs[name]) if name == "graph" else self.encoders[name](inputs[name]) for name in self.modalities}
        fused, adaptive_kl, diagnostics = self.fusion(encoded); latent, fusion_kl = self.bottleneck(fused)
        return latent, adaptive_kl, fusion_kl, diagnostics


class HIBSyn(nn.Module):
    def __init__(self, drug_dims: Dict[str, int], cell_dims: Dict[str, int], hidden_dim: int = 256, latent_dim: int = 128, graph_layers: int = 3, transformer_layers: int = 2, heads: int = 4, dropout: float = 0.2, temperature: float = 0.5, gate_prior: float = 0.5, redundancy_weight: float = 1.0):
        super().__init__()
        if latent_dim % heads: raise ValueError("latent_dim must be divisible by heads")
        self.drug_encoder = EntityEncoder(drug_dims, hidden_dim, latent_dim, graph_layers, dropout, temperature, gate_prior, redundancy_weight)
        self.cell_encoder = EntityEncoder(cell_dims, hidden_dim, latent_dim, graph_layers, dropout, temperature, gate_prior, redundancy_weight)
        self.entity_type = nn.Parameter(torch.zeros(2, latent_dim))
        layer = nn.TransformerEncoderLayer(latent_dim, heads, 4 * latent_dim, dropout, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, transformer_layers, norm=nn.LayerNorm(latent_dim))
        self.predictor = nn.Sequential(nn.Linear(3 * latent_dim, 2 * latent_dim), nn.LayerNorm(2 * latent_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * latent_dim, latent_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(latent_dim, 1))
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self, drug_a: Dict, drug_b: Dict, cell: Dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        z_a, adaptive_a, fusion_a, diagnostics_a = self.drug_encoder(drug_a)
        z_b, adaptive_b, fusion_b, diagnostics_b = self.drug_encoder(drug_b)
        z_c, adaptive_c, fusion_c, diagnostics_c = self.cell_encoder(cell)
        tokens = torch.stack((z_a + self.entity_type[0], z_b + self.entity_type[0], z_c + self.entity_type[1]), dim=1)
        tokens = self.transformer(tokens)
        prediction = self.predictor(torch.cat((tokens[:, 0], tokens[:, 1], tokens[:, 2]), dim=-1)).squeeze(-1)
        losses = {"adaptive_ib": (adaptive_a + adaptive_b + adaptive_c) / 3.0, "fusion_ib": (fusion_a + fusion_b + fusion_c) / 3.0}
        return prediction, losses, {"drug_a": diagnostics_a, "drug_b": diagnostics_b, "cell": diagnostics_c}
