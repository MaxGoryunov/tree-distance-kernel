"""
LeafKernelModel — trainable model based on Extra Trees leaf structure.

For each tree t we compute:
    f_t(x, x_k) = sum_{i=0}^{D_t} z_i * Ind[split_depth(x, x_k) == i]
               = z_{pair_dist_t[leaf(x), leaf(x_k)]}

where z_0=0, z_i = sum_{j=1}^i exp(zeta_j) — monotonically increasing
sequence parameterized via zeta (trainable).

Aggregation: f(x, x_k) = mean_t f_t(x, x_k)

Kernel:
    K(x, x_k) = exp(-[alpha * f(x, x_k) / R + (1-alpha) * d_euclid(x, x_k) / H])

Prediction (leave-one-out on training set):
    hat_y(x_i) = sum_{k != i} K~(x_i, x_k) * y_k,  K~ — normalized kernel

Loss: cross-entropy(softmax(hat_y), y)  for classification
      MSE(hat_y, y)                      for regression
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from typing import List, Optional, Tuple, Literal, Sequence


AggStrategy = Literal["dists", "kernels", "preds"]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _to_tensor(x, device, dtype=torch.float32) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(x, dtype=dtype, device=device)


def _build_z(zeta: Tensor) -> Tensor:
    """
    Builds a monotonically increasing sequence z from zeta parameters.

    z_0 = 0
    z_i = sum_{j=1}^{i} exp(zeta_{j-1})   for i = 1, ..., len(zeta)

    Returns a tensor of length len(zeta)+1.
    """
    steps = torch.exp(zeta)          # s_j > 0
    z = torch.cat([zeta.new_zeros(1), torch.cumsum(steps, dim=0)])
    return z                         # shape: (D+1,)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LeafKernelModel(nn.Module):
    """
    Parameters:
        pair_dists  — list of [N x n_train] matrices (int/long) for each tree.
                      pair_dists[t][i, j] = D_t - depth(LCA(leaf(i), leaf(j))),
                      pair_dists[t][i, i] = 0.
        max_depths  — list of maximum depths of trees (D_t).
                      Length of z_t = D_t + 1 (from 0 to D_t inclusive).
        n_classes   — number of classes (None → regression).
        
        init_log_R  — initial value of log(R).
        init_log_H  — initial value of log(H).
        init_logit_alpha — initial value of logit(alpha).
        l2_zeta     — L2 regularization on zeta (penalty for large steps).
    """

    def __init__(
        self,
        pair_dists: List[np.ndarray],
        max_depths: List[int],
        device,
        n_classes: Optional[int] = None,
        init_log_R: float = 0.0,
        init_log_H: float = 0.0,
        init_logit_alpha: float = 0.0,
        l2_zeta: float = 0.0,
        agg_strategy: AggStrategy = "dists",
    ):
        super().__init__()

        self.n_trees = len(pair_dists)
        self.device = device
        self.n_classes = n_classes
        self.l2_zeta = l2_zeta
        if agg_strategy not in ("dists", "kernels", "preds"):
            raise ValueError(
                f"Unknown agg_strategy={agg_strategy!r}. "
                f"Expected one of: 'dists', 'kernels', 'preds'."
            )
        self.agg_strategy = agg_strategy
        

        # Store pair_dists as non-trainable buffers
        for t, pd in enumerate(pair_dists):
            self.register_buffer(
                f"pair_dist_{t}",
                torch.tensor(pd, dtype=torch.long),
            )

        # Trainable z parameters for each tree
        # zeta_t has length D_t (steps), z_t has D_t+1 values (including z_0=0)
        self.zetas = nn.ParameterList([
            nn.Parameter(torch.zeros(d))   # initial steps = exp(0)=1
            for d in max_depths
        ])

        # Global kernel parameters
        self.log_R = nn.Parameter(torch.tensor(init_log_R))
        self.log_H = nn.Parameter(torch.tensor(init_log_H))
        self.logit_alpha = nn.Parameter(torch.tensor(init_logit_alpha))

    # ------------------------------------------------------------------
    # Helper properties
    # ------------------------------------------------------------------

    @property
    def R(self) -> Tensor:
        return torch.exp(self.log_R)

    @property
    def H(self) -> Tensor:
        return torch.exp(self.log_H)

    @property
    def alpha(self) -> Tensor:
        return torch.sigmoid(self.logit_alpha)

    def _get_pair_dist(self, t: int) -> Tensor:
        return getattr(self, f"pair_dist_{t}")

    # ------------------------------------------------------------------
    # Computing f(x, x_k) using tree structure
    # ------------------------------------------------------------------
    
    def _compute_tree_f(
        self,
        t: int,
        query_idx: Tensor,
        train_idx: Tensor,
    ) -> Tensor:
        pd = self._get_pair_dist(t)           # (L_t, L_t)
        z = _build_z(self.zetas[t])           # (D_t+1,)
        depth_matrix = pd[query_idx, :]       # (n_query, n_train)
        return z[depth_matrix]                # (n_query, n_train)
    
    def _compute_tree_fs(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
    ) -> List[Tensor]:
        return [
            self._compute_tree_f(t, query_idx_per_tree[t], train_idx_per_tree[t])
            for t in range(self.n_trees)
        ]
    
    def _compute_f_dists(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
    ) -> Tensor:
        f_list = self._compute_tree_fs(query_idx_per_tree, train_idx_per_tree)
        return torch.stack(f_list, dim=0).mean(dim=0)
    
    # ------------------------------------------------------------------
    # Kernel
    # ------------------------------------------------------------------

    def _compute_kernel(
        self,
        f: Tensor,              # (N, n_train)
        euclid_dists: Tensor,   # (N, n_train)
    ) -> Tensor:
        """
        K[i, k] = exp(-((1-alpha) * f[i,k] / R + alpha * d_euclid[i,k] / H))
        """
        alpha = self.alpha
        K = torch.exp(
            -((1.0 - alpha) * f / self.R + alpha * euclid_dists / self.H)
        )
        return K                # (N, n_train)
    
    def _compute_kernels_from_tree_fs(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
        euclid_dists: Tensor,
    ) -> List[Tensor]:
        f_list = self._compute_tree_fs(query_idx_per_tree, train_idx_per_tree)
        return [self._compute_kernel(f_t, euclid_dists) for f_t in f_list]

    def _compute_kernel_dists(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
        euclid_dists: Tensor,
    ) -> Tensor:
        f = self._compute_f_dists(query_idx_per_tree, train_idx_per_tree)
        return self._compute_kernel(f, euclid_dists)
    
    def _compute_kernel_kernels(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
        euclid_dists: Tensor,
    ) -> Tensor:
        K_list = self._compute_kernels_from_tree_fs(
            query_idx_per_tree,
            train_idx_per_tree,
            euclid_dists,
        )
        return torch.stack(K_list, dim=0).mean(dim=0)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    
    def _apply_loo_mask(self, K: Tensor, loo_mask: Optional[Tensor]) -> Tensor:
        if loo_mask is not None:
            K = K.masked_fill(loo_mask, 0.0)
        return K

    def _predict_from_kernel(
        self,
        K: Tensor,              # (N, n_train)
        train_labels: Tensor,   # (n_train, C) one-hot  or  (n_train,) regression
        loo_mask: Optional[Tensor] = None,  # (N, n_train) bool: True → zeroing elements
    ) -> Tensor:
        """
        hat_y[i] = sum_k K~[i,k] * y_k,  K~ — normalized kernel.

        loo_mask is used during training (leave-one-out): K[i, i_train] = 0.
        """
        if loo_mask is not None:
            K = K.masked_fill(loo_mask, 0.0)

        K_sum = K.sum(dim=1, keepdim=True).clamp(min=1e-12)
        K_norm = K / K_sum                  # (N, n_train)

        if train_labels.dim() == 1:
            # regression
            hat_y = (K_norm * train_labels.unsqueeze(0)).sum(dim=1)
        else:
            # Classification: train_labels (n_train, C)
            hat_y = K_norm @ train_labels   # (N, C)
        return hat_y
    
    def _predict_from_kernel_list(
        self,
        K_list: Sequence[Tensor],
        train_labels: Tensor,
        loo_mask: Optional[Tensor] = None,
    ) -> Tensor:
        preds = [
            self._predict_from_kernel(K, train_labels, loo_mask)
            for K in K_list
        ]
        return torch.stack(preds, dim=0).mean(dim=0)

    def _predict_generic(
        self,
        query_idx_per_tree: Sequence[Tensor],
        train_idx_per_tree: Sequence[Tensor],
        euclid_dists: Tensor,
        train_labels: Tensor,
        loo_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if self.agg_strategy == "dists":
            K = self._compute_kernel_dists(
                query_idx_per_tree, train_idx_per_tree, euclid_dists
            )
            
            return self._predict_from_kernel(K, train_labels, loo_mask)

        if self.agg_strategy == "kernels":
            K = self._compute_kernel_kernels(
                query_idx_per_tree, train_idx_per_tree, euclid_dists
            )
            return self._predict_from_kernel(K, train_labels, loo_mask)

        # preds
        K_list = self._compute_kernels_from_tree_fs(
            query_idx_per_tree, train_idx_per_tree, euclid_dists
        )
        return self._predict_from_kernel_list(K_list, train_labels, loo_mask)

    # ------------------------------------------------------------------
    # Forward (Train — LOO using train samples)
    # ------------------------------------------------------------------
    
    def forward(
        self,
        train_idx: Tensor,
        euclid_train_to_train: Tensor,
        train_labels: Tensor,
    ) -> Tensor:
        """
        LOO prediction for all train samples.
        train_idx — leaf indices for train samples.
        """
        query_idx_per_tree = [train_idx for _ in range(self.n_trees)]
        train_idx_per_tree = [train_idx for _ in range(self.n_trees)]

        n_train = train_idx.shape[0]
        loo_mask = torch.eye(n_train, dtype=torch.bool, device=self.device)

        return self._predict_generic(
            query_idx_per_tree=query_idx_per_tree,
            train_idx_per_tree=train_idx_per_tree,
            euclid_dists=euclid_train_to_train,
            train_labels=train_labels,
            loo_mask=loo_mask,
        )
    
    # ------------------------------------------------------------------
    # Predict (инференс — test точки против train)
    # ------------------------------------------------------------------
    
    def predict(
        self,
        test_idx: Tensor,
        train_idx: Tensor,
        euclid_test_to_train: Tensor,
        train_labels: Tensor,
    ) -> Tensor:
        query_idx_per_tree = [test_idx for _ in range(self.n_trees)]
        train_idx_per_tree = [train_idx for _ in range(self.n_trees)]

        return self._predict_generic(
            query_idx_per_tree=query_idx_per_tree,
            train_idx_per_tree=train_idx_per_tree,
            euclid_dists=euclid_test_to_train,
            train_labels=train_labels,
            loo_mask=None,
        )
    

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def loss(
        self,
        hat_y: Tensor,          # (N, C) or (N,)
        true_labels: Tensor,    # (N,) int classes or (N,) float
        reduction: str = "mean",
    ) -> Tensor:
        if self.n_classes is not None:
            # Classification: hat_y — averaged one-hot encodings, wrap in softmax via CE
            # true_labels — integer classes
            log_probs = torch.log_softmax(hat_y, dim=1)
            loss_val = nn.functional.nll_loss(log_probs, true_labels, reduction=reduction)
        else:
            loss_val = nn.functional.mse_loss(hat_y.squeeze(), true_labels.float(), reduction=reduction)

        # L2 regularization on zeta
        if self.l2_zeta > 0:
            reg = sum((z ** 2).sum() for z in self.zetas)
            loss_val = loss_val + self.l2_zeta * reg

        return loss_val


def compute_euclid_dists(test_points: np.ndarray, train_points: np.ndarray) -> np.ndarray:
    """L2-distances (N_test, N_train)."""
    diff = test_points[:, None, :] - train_points[None, :, :]   # (N_test, N_train, D)
    return np.sqrt((diff ** 2).sum(axis=2))


# ---------------------------------------------------------------------------
# Build model from pre-trained forest and pair_dists
# ---------------------------------------------------------------------------

def build_model_from_forest(
    extrees,
    pair_dists_list: List[np.ndarray],   # list of (N, n_train) matrices
    n_classes: Optional[int] = None,
    **model_kwargs,
) -> LeafKernelModel:
    """
    Creates a LeafKernelModel, extracting max_depths from a trained forest.

    pair_dists_list[t] — pair_dist matrix for t-th tree:
        pair_dist[i, j] = D_t - depth(LCA(leaf_i, leaf_j))
    """
    max_depths = []
    for t, tree in enumerate(extrees.estimators_):
        # Maximum value in the matrix = maximum depth of the tree
        max_depths.append(int(tree.get_depth()))

    return LeafKernelModel(
        pair_dists=pair_dists_list,
        max_depths=max_depths,
        n_classes=n_classes,
        **model_kwargs,
    )


class LeafKernelModelFixedAlpha(LeafKernelModel):
    """
    LeafKernelModel with optional fixed alpha.

    If fixed_alpha is not None — alpha is not trainable, but taken from a buffer.
    All other behavior is identical to the parent.
    """

    def __init__(
        self,
        *args,
        fixed_alpha: Optional[float] = None,
        **kwargs,
    ):
        # Forcefully remove init_logit_alpha from kwargs,
        # so that parent creates logit_alpha as a Parameter — then freeze.
        super().__init__(*args, **kwargs)

        self._fixed_alpha_mode = fixed_alpha is not None
        if self._fixed_alpha_mode:
            # Delete the trainable parameter logit_alpha and register a buffer
            del self.logit_alpha
            self.register_buffer(
                "_fixed_alpha_val",
                torch.tensor(float(fixed_alpha), dtype=torch.float32),
            )

    @property
    def alpha(self) -> Tensor:
        if self._fixed_alpha_mode:
            return self._fixed_alpha_val          # scalar tensor, no gradient flow
        return torch.sigmoid(self.logit_alpha)    # trainable, as in parent

