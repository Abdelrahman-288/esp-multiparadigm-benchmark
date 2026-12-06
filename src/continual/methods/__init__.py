"""Unified Continual Learning Strategy Factory."""
from typing import Any, Dict
import torch
import torch.nn as nn
from torch.optim import AdamW

from src.continual.methods.base import BaseCLStrategy
from src.continual.methods.bounds.finetune import FineTuningStrategy
from src.continual.methods.bounds.joint import JointStrategy
from src.continual.methods.bounds.cumulative import CumulativeStrategy
from src.continual.methods.replay.er import ExperienceReplayStrategy
from src.continual.methods.replay.balanced_er import ClassBalancedERStrategy
from src.continual.methods.replay.der import DERStrategy
from src.continual.methods.replay.gdumb import GDumbStrategy
from src.continual.methods.replay.agem import AGEMStrategy
from src.continual.methods.replay.icarl import iCaRLStrategy
from src.continual.methods.regularization.ewc import EWCStrategy
from src.continual.methods.regularization.online_ewc import OnlineEWCStrategy
from src.continual.methods.regularization.si import SynapticIntelligenceStrategy
from src.continual.methods.regularization.mas import MASStrategy
from src.continual.methods.regularization.lwf import LwFStrategy
from src.continual.methods.regularization.lucir import LUCIRStrategy
from src.continual.methods.papers.asbr_cl import ASBRCLStrategy
from src.continual.methods.papers.dggn_fscfd import DGGNStrategy
from src.continual.methods.papers.risca_replay import RiscaReplayStrategy
from src.continual.methods.papers.scil import SCILStrategy
from src.continual.methods.papers.uciln import UCILNStrategy
from src.continual.methods.papers.cir_buffer import CIRStrategy
from src.continual.methods.architecture.expansion import ExpansionStrategy, FosterStrategy, first_block_end
from src.continual.methods.architecture.expert_gate import ExpertGateStrategy


def build_strategy(
    name: str,
    model: nn.Module,
    optimizer_cls: Any = AdamW,
    lr: float = 0.003,
    weight_decay: float = 1e-4,
    buffer_size: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 42,
    **kwargs
) -> BaseCLStrategy:
    """Instantiates a Continual Learning baseline or upper/lower bound strategy."""
    name_clean = name.lower().replace("-", "_")
    optimizer_kwargs = {"lr": lr, "weight_decay": weight_decay}
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
    criterion = nn.CrossEntropyLoss()

    if name_clean in ["finetune", "fine_tuning", "ft"]:
        return FineTuningStrategy(model, optimizer, criterion, device=device)
    elif name_clean in ["joint"]:
        return JointStrategy(model, optimizer, criterion, device=device)
    elif name_clean in ["cumulative"]:
        return CumulativeStrategy(model, optimizer, criterion, device=device)
    elif name_clean in ["er", "experience_replay"]:
        return ExperienceReplayStrategy(
            model, optimizer, buffer_size=buffer_size, buffer_type="reservoir", criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["balanced_er", "class_balanced_er", "ber"]:
        return ClassBalancedERStrategy(
            model, optimizer, buffer_size=buffer_size, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["der", "dark_experience_replay"]:
        return DERStrategy(
            model, optimizer, buffer_size=buffer_size, is_der_plus=False, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["der_plus", "der++", "derplus"]:
        return DERStrategy(
            model, optimizer, buffer_size=buffer_size, is_der_plus=True, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["gdumb"]:
        return GDumbStrategy(
            model, optimizer_cls, optimizer_kwargs, buffer_size=buffer_size, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["agem", "a_gem"]:
        return AGEMStrategy(
            model, optimizer, buffer_size=buffer_size, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["icarl"]:
        return iCaRLStrategy(
            model, optimizer, buffer_size=buffer_size, criterion=criterion, device=device
        )
    elif name_clean in ["ewc"]:
        return EWCStrategy(
            model, optimizer, ewc_lambda=kwargs.get("ewc_lambda", 400.0), criterion=criterion, device=device
        )
    elif name_clean in ["online_ewc", "o_ewc"]:
        return OnlineEWCStrategy(
            model, optimizer, ewc_lambda=kwargs.get("ewc_lambda", 400.0), gamma=kwargs.get("gamma", 0.9), criterion=criterion, device=device
        )
    elif name_clean in ["si", "synaptic_intelligence"]:
        return SynapticIntelligenceStrategy(
            model, optimizer, c_param=kwargs.get("c_param", 1.0), xi=kwargs.get("xi", 0.1), criterion=criterion, device=device
        )
    elif name_clean in ["mas", "memory_aware_synapses"]:
        return MASStrategy(
            model, optimizer, mas_lambda=kwargs.get("mas_lambda", 1.0), criterion=criterion, device=device
        )
    elif name_clean in ["lwf", "learning_without_forgetting"]:
        return LwFStrategy(
            model, optimizer, temp=kwargs.get("temp", 2.0), lamb=kwargs.get("lamb", 1.0), criterion=criterion, device=device
        )
    elif name_clean in ["lucir"]:
        return LUCIRStrategy(
            model, optimizer, buffer_size=buffer_size, lamb_lf=kwargs.get("lamb_lf", 5.0), margin=kwargs.get("margin", 0.5), criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["asbr_cl", "asbr"]:
        return ASBRCLStrategy(
            model, optimizer, buffer_size=buffer_size, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["dggn_fscfd", "dggn"]:
        return DGGNStrategy(
            model, optimizer, buffer_size=buffer_size, alpha_coarse=kwargs.get("alpha_coarse", 0.5), beta_fine=kwargs.get("beta_fine", 0.5), criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["risca_replay", "risca"]:
        return RiscaReplayStrategy(
            model, optimizer, buffer_size=buffer_size, beta_mmd=kwargs.get("beta_mmd", 0.5), criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["scil"]:
        return SCILStrategy(
            model, optimizer, buffer_size=buffer_size, entropy_thresh=kwargs.get("entropy_thresh", 1.2), criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["uciln"]:
        return UCILNStrategy(
            model, optimizer, buffer_size=buffer_size, lamb_contrast=kwargs.get("lamb_contrast", 0.5), criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["cir_buffer", "cir"]:
        return CIRStrategy(
            model, optimizer, buffer_size=buffer_size, criterion=criterion, device=device, seed=seed
        )
    elif name_clean in ["dyn_expand", "memo"]:
        shared = first_block_end(model.backbone) if name_clean == "memo" else 0
        return ExpansionStrategy(
            model, optimizer_cls, optimizer_kwargs, buffer_size=buffer_size, shared_prefix=shared,
            aux_weight=kwargs.get("aux_weight", 1.0), criterion=criterion, device=device, seed=seed
        )
    elif name_clean == "foster":
        return FosterStrategy(
            model, optimizer_cls, optimizer_kwargs, buffer_size=buffer_size, shared_prefix=0,
            aux_weight=kwargs.get("aux_weight", 1.0), kd_weight=kwargs.get("kd_weight", 1.0),
            criterion=criterion, device=device, seed=seed
        )
    elif name_clean == "expert_gate":
        return ExpertGateStrategy(model, optimizer_cls, optimizer_kwargs, criterion=criterion, device=device)
    else:
        raise ValueError(f"Unknown strategy name: {name}")
