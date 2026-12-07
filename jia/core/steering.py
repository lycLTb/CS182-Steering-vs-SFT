"""One fp32 vector added after a zero-based decoder block, at every token."""
import math
import torch


class Steering(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.handle = None

    def install(self, model, layer, alpha=1.0):
        if not 0 <= layer < len(model.model.layers):
            raise ValueError(f"Invalid zero-based block index: {layer}")
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        if self.vector.numel() != model.config.hidden_size:
            raise ValueError("Steering vector hidden size does not match model")
        self.remove()

        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            steered = hidden + alpha * self.vector.to(device=hidden.device, dtype=hidden.dtype)
            return (steered, *output[1:]) if isinstance(output, tuple) else steered

        self.handle = model.model.layers[layer].register_forward_hook(hook)
        return self

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


class SteeringFlops:
    """Dense model estimate: same real-token/head convention as the soft-prompt plot.

    Forward runs all blocks; activation backward runs only blocks AFTER injection.
    Also record a response-head-only estimate matching the chunked loss execution.
    Neither estimate includes mixers, checkpoint recomputation or optimizer work.
    """
    def __init__(self, model, layer):
        emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        total = sum(p.numel() for p in model.parameters())
        self.n_eff = total - emb.numel() + (head.numel() if emb.data_ptr() == head.data_ptr() else 0)
        self.head = head.numel()
        self.suffix = sum(p.numel() for block in model.model.layers[layer + 1:] for p in block.parameters())
        self.suffix += sum(p.numel() for p in model.model.norm.parameters()) + self.head

    def batch(self, tokens, supervised_tokens):
        common = 2 * (self.n_eff + self.suffix) * tokens
        executed = common - 4 * self.head * (tokens - supervised_tokens)
        return common, executed

    def describe(self):
        return {"n_eff": self.n_eff, "n_backward": self.suffix, "head_parameters": self.head,
                "formula": "2*(N_eff + N_after_injection_including_norm_and_head)*T",
                "executed_matmul_formula": "train_flops - 4*N_head*(T-R)",
                "tokens": "T=real prompt+response tokens, padding excluded; R=shifted supervised tokens",
                "excluded": "attention/DeltaNet mixing, recomputation, optimizer, untimed warmup",
                "status": "Dense real-token convention; confirm common accounting with team."}
