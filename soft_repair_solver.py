import torch


class SoftRepairSolver(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W_pred_batch, S_matrix, lambda_penalty, SLATE_SIZE, alpha=10.0, temp=1.0):
        """
        Straight-through style repair: forward pass uses hard top-k selection (binary z),
        backward pass uses gradients through a smooth sigmoid approximation (soft z).

        Inputs:
            W_pred_batch: [B, d] predicted weights
            S_matrix: [d, d] diversity matrix (numpy or tensor)
            lambda_penalty: scalar (not used for z computation here, but kept for API parity)
            SLATE_SIZE: integer k
            alpha: slope of the sigmoid used for soft approximation
            temp: unused (kept for API parity)

        Returns:
            Z_hard: [B, d] binary selections (float32)
        """
        device = W_pred_batch.device
        if not torch.is_tensor(S_matrix):
            S_tensor = torch.tensor(S_matrix, dtype=torch.float32, device=device)
        else:
            S_tensor = S_matrix.to(device)

        B, d = W_pred_batch.shape

        soft_z_list = []
        hard_z_list = []
        sigmoid_inputs = []

        for b in range(B):
            scores = W_pred_batch[b]
            # compute k-th largest value as threshold
            if SLATE_SIZE >= d:
                kth_val = torch.min(scores) - 1.0
            else:
                kth_val = torch.topk(scores, SLATE_SIZE, largest=True)[0][-1]

            # soft approximation centered at kth value
            s_in = alpha * (scores - kth_val)
            soft_z = torch.sigmoid(s_in)

            # hard selection for forward pass
            topk_idx = torch.topk(scores, SLATE_SIZE, largest=True)[1]
            hard = torch.zeros_like(scores, dtype=torch.float32)
            hard[topk_idx] = 1.0

            soft_z_list.append(soft_z)
            hard_z_list.append(hard)
            sigmoid_inputs.append(s_in)

        soft_z_batch = torch.stack(soft_z_list, dim=0)
        hard_z_batch = torch.stack(hard_z_list, dim=0)
        sigmoid_inputs = torch.stack(sigmoid_inputs, dim=0)

        # Save for backward: sigmoid inputs and soft_z
        ctx.save_for_backward(sigmoid_inputs, soft_z_batch, S_tensor)
        ctx.alpha = alpha

        return hard_z_batch

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: [B, d] gradient w.r.t. output (hard z)
        sigmoid_inputs, soft_z_batch, S_tensor = ctx.saved_tensors
        alpha = ctx.alpha

        # derivative of sigmoid wrt input: s * (1-s)
        sigmoid_grad = soft_z_batch * (1.0 - soft_z_batch) * alpha

        # Straight-through: map grad_output -> grad_scores by multiplying with sigmoid_grad
        # Also incorporate the gradient that would arise from the diversity quadratic penalty
        # If a downstream loss included diversity term L_div = lambda * z^T S z,
        # its gradient wrt z is (lambda * (S + S^T) z). We let the outer training loop include
        # the penalty in the loss; here we only approximate d z / d scores.

        grad_scores = grad_output * sigmoid_grad

        # Sum across dimensions already accounted; ensure same device/dtype
        return grad_scores, None, None, None, None, None


def apply_soft_repair(W_pred_batch, S_matrix, lambda_penalty, SLATE_SIZE, alpha=10.0, temp=1.0):
    """Convenience wrapper: returns hard z (forward) while enabling straight-through gradients."""
    return SoftRepairSolver.apply(W_pred_batch, S_matrix, lambda_penalty, SLATE_SIZE, alpha, temp)
