# Angus Dempster, Daniel F Schmidt, Geoffrey I Webb
import numpy as np
import torch

# from experiments.hydra import Hydra
from classes.models.hydra_original import Hydra
import torch.nn.functional as F

# HYDRA: Competing Convolutional Kernels for Fast and Accurate Time Series Classification
# https://arxiv.org/abs/2203.13652

# Implementation of Hydra which utilises Macs MPS GPU
# TODO: Should we try test it on CUDA?
class UpdatedHydra(Hydra):
    def __init__(self, input_length, k=8, g=64, seed=42):
        # 1. Run the parent initialization (this sets up self.W automatically!)
        super().__init__(input_length=input_length, k=k, g=g, seed=seed)

    def batch(self, X, batch_size: int | None = None, target_elements=3_600, max_conv_elements=40_000_000):
        """
        Transform X in chunks.

        batch_size=None picks a device-dependent default:
          * CUDA : memory-based. One convolution output is (batch, h*k, length) floats, so the batch is the largest size (<= 256) for which
                   that stays under `max_conv_elements` (4e7 floats = 160 MB). The original Apple-silicon rule below gives a batch of 2 for
                   a 1460-point series, which on CUDA is about 3x slower than any fixed batch >= 64 (measured on ACSF1, RTX 3070).
          * other: the original Apple-silicon SLC-aware rule, unchanged (min(256, target_elements // length)).

        NOTE: under TF32 (PyTorch's default for cuDNN convolutions on Ampere GPUs) the output depends on the batch size, because cuDNN picks
        different algorithms for different shapes and HYDRA's argmax/argmin counting amplifies the ~1e-3 relative differences. Run with
        torch.backends.cudnn.allow_tf32 = False (and torch.backends.cuda.matmul.allow_tf32 = False) for batch-size-independent results.
        """
        if batch_size is None:
            seq_length = X.shape[-1]
            if X.device.type == "cuda":
                batch_size = max(1, min(256, int(max_conv_elements // (self.h * self.k * seq_length))))
            else:
                # Our custom Apple Silicon SLC-aware batching
                # We learned that batch sizes that are too big cause cache spilling on MPS
                batch_size = max(1, min(256, target_elements // seq_length))
        num_examples = X.shape[0]
        if num_examples <= batch_size:
            return self(X)
        else:
            Z = []
            for batch in X.split(batch_size, dim=0):
                Z.append(self(batch))
            return torch.cat(Z)


    def forward(self, X):
        # Overridden forward pass using our python lists to prevent .item() stalls
        num_examples = X.shape[0]

        if self.divisor > 1:
            diff_X = torch.diff(X)

        Z = []

        for dilation_index in range(self.num_dilations):
            # Using our lists instead of tensor.item()!
            d = self.dilations[dilation_index].item()
            p = self.paddings[dilation_index].item()

            for diff_index in range(self.divisor):
                _Z = F.conv1d(X if diff_index == 0 else diff_X,
                              self.W[dilation_index, diff_index],
                              dilation=d, padding=p).view(num_examples, self.h, self.k, -1)

                max_values, max_indices = _Z.max(2)
                count_max = torch.zeros(num_examples, self.h, self.k, device=X.device)
                count_max.scatter_add_(-1, max_indices, max_values)

                min_values, min_indices = _Z.min(2)
                count_min = torch.zeros(num_examples, self.h, self.k, device=X.device)
                count_min.scatter_add_(-1, min_indices, torch.ones_like(min_values))

                Z.append(count_max)
                Z.append(count_min)

        Z = torch.cat(Z, 1).view(num_examples, -1)
        return Z
    


    # ------------------------------------------------------------------------------------------------------------------
    # Saliency projection (fast, batched). Same arithmetic as get_saliency_map_reference() below, run on the device for a whole
    # batch: no GPU->CPU copies per dilation/branch and no np.add.at. Verified equal to the reference to float32 round-off
    # (scripts/review_response/00_selftest.py); about 9x faster on CPU and 9-50x on an RTX 3070 for a single series, ~1000x per
    # series when many series are explained together.
    # ------------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def get_saliency_map_batch(self, X, w_adjusted, saliency_variant="combined", gross=False, max_conv_elements=200_000_000):
        """
        X          : (B, 1, L) tensor on the model's device
        w_adjusted : (M,) or (B, M) tensor = ridge weights divided by the scaler's sigma (per class / per sample)
        returns    : (B, L) float32 tensor on the same device.  gross=True sums |contribution| (no sign cancellation).
        """
        from classes.fast_projection import project_batch   # local import: keeps this module importable on its own

        self.eval()
        B, _, L = X.shape
        w = w_adjusted if w_adjusted.ndim == 2 else w_adjusted.unsqueeze(0).expand(B, -1)
        step = max(1, int(max_conv_elements // (self.h * self.k * L)))
        outs = [project_batch(self, X[s:s + step], w[s:s + step], variant=saliency_variant, gross=gross) for s in range(0, B, step)]
        return torch.cat(outs, 0)

    def get_saliency_map(self, X_single, ridge_classifier, scaler, class_index=0, saliency_variant="combined"):
        """
        Saliency map for ONE series (same signature and output as before): (L,) float32 numpy array.
        Variants: "combined" (proposed max + min rule), "max_only", "min_only", "min_activation_scaled".
        """
        coef = ridge_classifier.coef_
        # coef_ is 1D (n_features,) for binary RidgeClassifierCV and must be used as-is; (1, n_features) for some configurations.
        w_ridge = coef if coef.ndim == 1 else (coef[0] if coef.shape[0] == 1 else coef[class_index])
        device = X_single.device
        w = torch.as_tensor(np.asarray(w_ridge), dtype=torch.float32, device=device) / scaler.sigma.to(device)
        X = X_single.reshape(1, 1, -1)
        return self.get_saliency_map_batch(X, w, saliency_variant)[0].detach().cpu().numpy().astype(np.float32)

    def get_saliency_maps(self, X, ridge_classifier, scaler, class_indices=None, saliency_variant="combined"):
        """
        Saliency maps for many series at once. X: (B, 1, L) tensor; class_indices: (B,) ints (ignored for binary classifiers).
        returns (B, L) float32 numpy array.
        """
        coef = np.asarray(ridge_classifier.coef_)
        device = X.device
        sigma = scaler.sigma.to(device)
        if coef.ndim == 1 or coef.shape[0] == 1:
            w = torch.as_tensor(coef.reshape(-1), dtype=torch.float32, device=device) / sigma
        else:
            if class_indices is None:
                raise ValueError("class_indices is required for multiclass classifiers")
            w = torch.as_tensor(coef[np.asarray(class_indices)], dtype=torch.float32, device=device) / sigma
        return self.get_saliency_map_batch(X, w, saliency_variant).detach().cpu().numpy().astype(np.float32)

    def get_saliency_map_reference(
        self,
        X_single,
        ridge_classifier,
        scaler,
        class_index=0,
        saliency_variant="combined",
    ):
        """
        REFERENCE implementation (the original per-series numpy version; slow: GPU->CPU copies and np.add.at per dilation/branch).
        Kept so that tests and speed benchmarks have an independent baseline for get_saliency_map().

        Vectorised saliency projection.

        Variants:
        - "combined": proposed max + min rule
        - "max_only": only max-competition features
        - "min_only": only min-competition/count features
        - "min_activation_scaled": max rule plus min features scaled by min activation
        """
        self.eval()

        if saliency_variant not in {
            "combined",
            "max_only",
            "min_only",
            "min_activation_scaled",
        }:
            raise ValueError(f"Unknown saliency_variant: {saliency_variant}")

        # Ridge weights for the target class.
        # See the matching comment in get_saliency_map() above: coef_ is 1D
        # (n_features,) for binary RidgeClassifierCV and must be used as-is,
        # not indexed with [0] (which would collapse it to a single scalar).
        if ridge_classifier.coef_.ndim == 1:
            w_ridge = ridge_classifier.coef_
        elif ridge_classifier.coef_.shape[0] == 1:
            w_ridge = ridge_classifier.coef_[0]
        else:
            w_ridge = ridge_classifier.coef_[class_index]

        # Map classifier weights back through the scaler
        sigma = scaler.sigma.detach().cpu().numpy()
        w_adjusted = w_ridge / sigma

        seq_length = X_single.shape[-1]
        saliency_map = np.zeros(seq_length, dtype=np.float32)

        if self.divisor > 1:
            diff_X = torch.diff(X_single)

        feature_offset = 0
        g_idx = np.arange(self.h)[:, None]

        for dilation_index in range(self.num_dilations):
            d = int(self.dilations[dilation_index].item())
            p = int(self.paddings[dilation_index].item())

            for diff_index in range(self.divisor):
                with torch.inference_mode():
                    _Z = F.conv1d(
                        X_single if diff_index == 0 else diff_X,
                        self.W[dilation_index, diff_index],
                        dilation=d,
                        padding=p,
                    ).view(1, self.h, self.k, -1)

                    max_values, max_indices = _Z.max(2)
                    min_values, min_indices = _Z.min(2)

                max_vals_np = max_values.squeeze(0).detach().cpu().numpy()
                max_idx_np = max_indices.squeeze(0).detach().cpu().numpy()

                min_vals_np = min_values.squeeze(0).detach().cpu().numpy()
                min_idx_np = min_indices.squeeze(0).detach().cpu().numpy()

                T_out = max_vals_np.shape[1]
                block_size = self.h * self.k

                # Classifier weights for max-count features
                weights_max = w_adjusted[
                    feature_offset: feature_offset + block_size
                ].reshape(self.h, self.k)
                feature_offset += block_size

                # Classifier weights for min-count features
                weights_min = w_adjusted[
                    feature_offset: feature_offset + block_size
                ].reshape(self.h, self.k)
                feature_offset += block_size

                # ---------------------------------------------------------
                # Max-feature contribution:
                # HYDRA's max branch stores positive activation magnitudes,
                # so attribution uses activation × adjusted classifier weight.
                # ---------------------------------------------------------
                max_weights = weights_max[g_idx, max_idx_np]
                max_contrib = max_vals_np * max_weights
                max_contrib = np.where(max_vals_np > 0, max_contrib, 0.0)

                # ---------------------------------------------------------
                # Min-feature contribution:
                # HYDRA's min branch stores occurrence counts, so the proposed
                # rule uses the adjusted classifier weight alone.
                # ---------------------------------------------------------
                min_weights = weights_min[g_idx, min_idx_np]
                min_contrib = min_weights

                # ---------------------------------------------------------
                # Ablation variants
                # ---------------------------------------------------------
                if saliency_variant == "combined":
                    pass

                elif saliency_variant == "max_only":
                    min_contrib = np.zeros_like(min_contrib)

                elif saliency_variant == "min_only":
                    max_contrib = np.zeros_like(max_contrib)

                elif saliency_variant == "min_activation_scaled":
                    # Tests the alternative design: treating min features as if
                    # they were activation-valued rather than count-valued.
                    min_contrib = min_vals_np * min_weights

                t_idx = np.arange(T_out, dtype=np.int64)

                # Accumulate onto the original time axis.
                # Only loop over the 9 receptive-field offsets; group/time work is vectorised.
                for kernel_step in range(9):
                    orig_t = t_idx - p + kernel_step * d
                    valid = (orig_t >= 0) & (orig_t < seq_length)

                    if not np.any(valid):
                        continue

                    target_idx = orig_t[valid]

                    np.add.at(
                        saliency_map,
                        np.broadcast_to(
                            target_idx,
                            (self.h, target_idx.shape[0]),
                        ).ravel(),
                        max_contrib[:, valid].ravel(),
                    )

                    np.add.at(
                        saliency_map,
                        np.broadcast_to(
                            target_idx,
                            (self.h, target_idx.shape[0]),
                        ).ravel(),
                        min_contrib[:, valid].ravel(),
                    )

        return saliency_map.astype(np.float32)

    # The earlier, fully commented-out per-timestep loop implementation was removed here; it is in the git history.
