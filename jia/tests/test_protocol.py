"""CPU integration checks; no weights downloaded and no judge requests."""
import copy
import json
import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from jia.core.protocol import REPO, data_manifest, load_source, read_jsonl
from jia.core.steering import Steering, SteeringFlops
from jia.scripts.train_steering import optimizer_updates, parser, train, validate
from jia.scripts.train_search import plan_runs, command


class Tokenizer:
    eos_token = "~"
    pad_token_id = 0

    def get_vocab(self):
        return {"~": 1}

    def apply_chat_template(self, messages, **kwargs):
        return "USER:" + messages[0]["content"] + "ASSISTANT:"

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[ord(c) % 31 + 1 for c in text])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.Tanh()) for _ in range(4)])
        self.norm = nn.LayerNorm(8)

    def forward(self, input_ids, attention_mask=None):
        h = self.embed_tokens(input_ids)
        for block in self.layers:
            h = block(h)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8, use_cache=False)
        self.model = Decoder()
        self.lm_head = nn.Linear(8, 32, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def gradient_checkpointing_enable(self, **kwargs):
        pass


class ProtocolTests(unittest.TestCase):
    def test_training_queue_uses_the_restored_schedule(self):
        config = REPO / "jia/config"
        manifests = {"training_lr1e-1.json": 0.1, "training_lr3e-2.json": 0.03, "training_lr1e-2.json": 0.01}
        for name, lr in manifests.items():
            with self.subTest(manifest=name):
                jobs = plan_runs(config / name)
                self.assertEqual([job["lr"] for job in jobs], [lr])
                cmd = command(jobs[0])
                self.assertEqual(float(cmd[cmd.index("--lr") + 1]), lr)
                self.assertEqual(cmd[cmd.index("--layer") + 1], "11")
                self.assertEqual(cmd[cmd.index("--batch_size") + 1], "8")
                self.assertEqual(cmd[cmd.index("--save_at_examples") + 1], "16,32,64,128,256,512,1024,2048,4096,8192")
                self.assertNotIn("--max_steps", cmd)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "bad.json"
            manifest.write_text(json.dumps({"runs": [
                {"run_dir": "jia/runs/test", "lr": .03}, {"run_dir": "jia/runs/test", "lr": .01}]}))
            with self.assertRaises(ValueError):
                plan_runs(manifest)

    def test_mac_defaults_and_fixed_injection(self):
        args = parser().parse_args(["--out_dir", "unused"])
        self.assertEqual(args.device, "mps")
        self.assertEqual(args.layer, 11)
        self.assertEqual([optimizer_updates(b, 4000, args.batch_size) for b in validate(args, 4000)],
                         [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])

    def test_direct_cli_entry_points_without_gpu(self):
        for script, args in (
            ("train_steering.py", ["--out_dir", str(REPO / "jia/runs/_cli_test"), "--dry_run"]),
            ("train_search.py", ["start", "--manifest", str(REPO / "jia/config/training_lr1e-2.json"), "--dry_run"]),
            ("prepare_data.py", ["--help"]),
        ):
            result = subprocess.run([sys.executable, str(REPO / "jia/scripts" / script), *args],
                                    cwd=tempfile.gettempdir(), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_training_queue_requires_an_explicit_manifest(self):
        result = subprocess.run([sys.executable, str(REPO / "jia/scripts/train_search.py"), "start", "--dry_run"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("start requires --manifest", result.stderr)

    def test_shared_data_and_overlap_are_reproducible(self):
        m = data_manifest()
        self.assertEqual(m["files"]["train"]["n"], 4000)
        self.assertEqual(m["files"]["dev"]["n"], 400)
        self.assertEqual([(r["splits"], r["n"]) for r in m["train_overlaps"]], [(["train", "xstest"], 1)])

    def test_hook_location_and_gradient_boundary(self):
        torch.manual_seed(1)
        model = TinyLM().requires_grad_(False)
        steer = Steering(8).install(model, 1)
        with torch.no_grad():
            steer.vector.copy_(torch.arange(8).float() / 10)
        captured = {}
        for i, block in enumerate(model.model.layers):
            block.register_forward_hook(lambda m, ins, out, i=i: captured.update({i: out}))
        ids = torch.tensor([[1, 2, 3]])
        hidden = model.model(ids).last_hidden_state
        self.assertFalse(captured[0].requires_grad)
        self.assertTrue(captured[1].requires_grad)
        raw = model.model.layers[1][1](model.model.layers[1][0](captured[0]))
        self.assertTrue(torch.allclose(captured[1], raw + steer.vector))
        model.lm_head(hidden).square().sum().backward()
        self.assertGreater(steer.vector.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        steer.remove()
        base = model.model(ids).last_hidden_state
        self.assertFalse(torch.allclose(hidden, base))

    def test_shared_chunked_loss_matches_full_shifted_ce_and_gradient(self):
        torch.manual_seed(2)
        model = TinyLM().requires_grad_(False)
        steer = Steering(8).install(model, 1)
        ids = torch.tensor([[1, 2, 3, 4], [3, 2, 1, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
        labels = torch.tensor([[-100, -100, 3, 4], [-100, 2, 1, -100]])
        shared = load_source("shared_loss_test", REPO / "yanchi/core/sft_loss.py")
        loss = shared.causal_lm_loss(model, ids, mask, labels, chunk=1)
        loss.backward()
        grad = steer.vector.grad.clone()
        steer.vector.grad = None
        logits = model.lm_head(model.model(ids, mask).last_hidden_state)[:, :-1]
        full = nn.functional.cross_entropy(logits.reshape(-1, 32).float(), labels[:, 1:].reshape(-1))
        full.backward()
        self.assertAlmostEqual(loss.item(), full.item(), places=6)
        torch.testing.assert_close(grad, steer.vector.grad, atol=1e-6, rtol=1e-5)
        steer.remove()

    def test_exact_budget_and_stopped_run_equivalence(self):
        torch.manual_seed(3)
        model = TinyLM()
        weights = copy.deepcopy(model.state_dict())
        rows = [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(16)]
        with tempfile.TemporaryDirectory() as folder:
            checkpoints = []
            for name, max_steps in (("full", 0), ("stopped", 1)):
                args = parser().parse_args(["--out_dir", str(Path(folder) / name),
                                            "--device", "cpu", "--save_at_examples", "8,16,24,32,40", "--max_steps", str(max_steps),
                                            "--untimed_warmup_batches", "1", "--log_every", "1"])
                args.layer = 1  # Four-block test fixture; production CLI fixes the real model at 11.
                run_model = TinyLM()
                run_model.load_state_dict(weights)
                frozen = copy.deepcopy(run_model.state_dict())
                final = train(args, run_model, Tokenizer(), copy.deepcopy(rows), {})
                for k, value in run_model.state_dict().items():
                    torch.testing.assert_close(value, frozen[k], atol=0, rtol=0)
                checkpoints.append(torch.load(args.out_dir / "checkpoint_8ex/vector.pt", weights_only=True))
                self.assertEqual(final["examples_seen"], 40 if max_steps == 0 else 8)
                self.assertGreater(final["train_flops"], final["executed_matmul_flops"])
                self.assertTrue(final["smoke"] == bool(max_steps))
                if max_steps == 0:
                    self.assertEqual(final["step"], 5)
                    self.assertEqual(final["completed_epochs"], 2)
                    self.assertEqual(final["examples_into_epoch"], 8)
                    self.assertEqual({d.name for d in args.out_dir.glob("checkpoint_*")},
                                     {f"checkpoint_{b}ex" for b in (8, 16, 24, 32, 40)})
                    for budget in (8, 16, 24, 32, 40):
                        state = json.loads((args.out_dir / f"checkpoint_{budget}ex/train_state.json").read_text())
                        self.assertEqual(state["examples_seen"], budget)
                        self.assertEqual(state["step"], budget // 8)
                    self.assertEqual([row["examples_seen"] for row in read_jsonl(args.out_dir / "train_log.jsonl")],
                                     [8, 16, 24, 32, 40])
                with self.assertRaises(FileExistsError):
                    train(args, run_model, Tokenizer(), copy.deepcopy(rows), {})
            torch.testing.assert_close(*checkpoints, atol=0, rtol=0)

    def test_checkpoint_alignment_after_a_partial_epoch_batch(self):
        args = parser().parse_args(["--out_dir", "unused", "--save_at_examples", "4001,4009"])
        self.assertEqual(validate(args, 4001), [4001, 4009])
        self.assertEqual(optimizer_updates(4009, 4001, 8), 502)
        with self.assertRaises(ValueError):
            validate(parser().parse_args(["--out_dir", "unused", "--save_at_examples", "4008"]), 4001)

    def test_compute_boundary(self):
        model = TinyLM()
        early, late = SteeringFlops(model, 0), SteeringFlops(model, 3)
        self.assertGreater(early.batch(100, 20)[0], late.batch(100, 20)[0])
        self.assertEqual(early.batch(100, 100)[0], early.batch(100, 100)[1])

    def test_real_qwen_hybrid_with_checkpointing(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        cfg = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention"] * 3 + ["full_attention"])
        model = Qwen3_5ForCausalLM(cfg).float().requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        model.config.use_cache = False
        steer = Steering(16).install(model, 1)
        ids = torch.tensor([[1, 2, 3, 4], [3, 2, 1, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
        labels = torch.tensor([[-100, -100, 3, 4], [-100, 2, 1, -100]])
        shared = load_source("qwen_hybrid_loss_test", REPO / "yanchi/core/sft_loss.py")
        value = shared.causal_lm_loss(model, ids, mask, labels, chunk=2)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertGreater(steer.vector.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        steer.remove()


if __name__ == "__main__":
    unittest.main()
