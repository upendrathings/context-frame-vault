"""
Context-Frame Vault & Delta Vault (v2.0) Benchmark
Evaluates gate-weighted erase-then-write KV-cache compression on a frozen
12-layer GPT-2 (768d) under dynamic state updates with adversarial decoys.
"""

import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SECTORS = [
    "Alpha", "Beta", "Gamma", "Delta", "Omega", "Sigma", "Apex", "Nova",
    "Titan", "Orion", "Vortex", "Nexus", "Vector", "Matrix", "Prime", "Core",
]
CODES = [str(c) for c in range(100, 900, 25)]  # 32 distinct 3-digit codes


def generate_state_update_batch(
    sec_ids,
    code_ids,
    filler_ids,
    real_prefix,
    decoy_prefix,
    query_prefix,
    device,
    batch_size=600,
    num_needles=8,
    num_updates=4,
    num_decoys=8,
):
    batch_seqs, batch_targets = [], []
    for _ in range(batch_size):
        chosen_sec = random.sample(range(len(sec_ids)), num_needles)
        initial_cod = random.sample(range(len(code_ids)), num_needles)

        # Track the latest valid code for each of the 8 sectors
        latest_code = {s: c for s, c in zip(chosen_sec, initial_cod)}

        # First half of document: 8 initial real passkeys + 4 decoys + 2 fillers
        early_clauses = []
        for s_idx, c_idx in zip(chosen_sec, initial_cod):
            early_clauses.append(real_prefix + [sec_ids[s_idx], code_ids[c_idx]])
        for _ in range(num_decoys // 2):
            early_clauses.append(
                decoy_prefix + [random.choice(sec_ids), random.choice(code_ids)]
            )
        for _ in range(2):
            early_clauses.append(filler_ids)
        random.shuffle(early_clauses)

        # Second half of document: 4 sectors get updated codes + 4 decoys + 2 fillers
        late_clauses = []
        updated_secs = random.sample(chosen_sec, num_updates)
        for s_idx in updated_secs:
            new_c = random.choice(
                [c for c in range(len(code_ids)) if c != latest_code[s_idx]]
            )
            latest_code[s_idx] = new_c
            late_clauses.append(real_prefix + [sec_ids[s_idx], code_ids[new_c]])
        for _ in range(num_decoys // 2):
            # Force decoys to reuse updated sector names to test overwrite filtering
            d_s = sec_ids[random.choice(updated_secs)]
            late_clauses.append(decoy_prefix + [d_s, random.choice(code_ids)])
        for _ in range(2):
            late_clauses.append(filler_ids)
        random.shuffle(late_clauses)

        seq = [tok for clause in (early_clauses + late_clauses) for tok in clause]

        # Query one of the 4 updated sectors to test true state-overwrite tracking
        q_sec_idx = random.choice(updated_secs)
        seq = seq + query_prefix + [sec_ids[q_sec_idx]]

        batch_seqs.append(seq)
        batch_targets.append(latest_code[q_sec_idx])

    return (
        torch.tensor(batch_seqs, dtype=torch.long, device=device),
        torch.tensor(batch_targets, dtype=torch.long, device=device),
    )


class DeltaOverwriteVault(nn.Module):
    """v2.0 Gate-Weighted Erase-Then-Write (Delta Rule) Vault."""

    def __init__(
        self,
        num_codes,
        vault_trigger_id,
        d_gpt=768,
        d_proj=64,
        vault_slots=8,
        mode="v20_delta_vault",
    ):
        super().__init__()
        self.mode = mode
        self.vault_slots = vault_slots
        self.d_proj = d_proj
        self.vault_trigger_id = vault_trigger_id

        self.context_gate = nn.Sequential(
            nn.Linear(d_gpt * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.q_ex = nn.Linear(d_gpt, d_proj, bias=False)
        self.k_ex = nn.Linear(d_gpt, d_proj, bias=False)
        self.v_ex = nn.Linear(d_gpt, d_proj, bias=False)
        self.temp = nn.Parameter(torch.tensor(4.0))
        self.classifier = nn.Linear(d_proj, num_codes)

    def forward(self, idx, x, tok_surprisal):
        device = x.device
        B, N, _ = x.shape
        x_prev = x[:, :-3, :]
        x_keys = x[:, 1:-2, :]
        x_vals = x[:, 2:-1, :]
        x_query = x[:, -1:, :]
        key_surprisal = tok_surprisal[:, :-2]
        M = x_keys.shape[1]

        q_e, k_e, v_e = self.q_ex(x_query), self.k_ex(x_keys), self.v_ex(x_vals)
        is_vault_clause = (idx[:, :-3] == self.vault_trigger_id).float()

        if self.mode == "naive_gpt2_surprisal":
            routing_score = key_surprisal
            gate_loss = torch.tensor(0.0, device=device)
        else:
            ctx_frame = torch.cat([x_prev, x_keys], dim=-1)
            utility_logits = self.context_gate(ctx_frame).squeeze(-1)
            gate_prob = torch.sigmoid(utility_logits)
            routing_score = torch.log1p(key_surprisal) * gate_prob
            gate_loss = F.binary_cross_entropy_with_logits(
                utility_logits,
                is_vault_clause,
                pos_weight=torch.tensor([20.0], device=device),
            )

            if self.mode == "v20_delta_vault":
                # Erase-then-write: check if the same key appears at a later position j > i
                k_norm = F.normalize(x_keys.detach(), p=2, dim=-1)
                same_key = (
                    torch.matmul(k_norm, k_norm.transpose(-1, -2)) > 0.99
                ).float()
                future_mask = torch.triu(
                    torch.ones(M, M, device=device), diagonal=1
                ).unsqueeze(0)

                # Max gate probability of any future token j > i sharing the same key
                later_valid_update = (
                    same_key * future_mask * gate_prob.unsqueeze(1)
                ).max(dim=-1).values
                # Erase stale slot score when overwritten by a valid update (decoys stay ~0)
                routing_score = routing_score * (1.0 - later_valid_update)

        _, vault_idx = torch.topk(routing_score, k=self.vault_slots, dim=-1)
        b_idx = torch.arange(B, device=device).unsqueeze(-1)
        k_vault, v_vault = k_e[b_idx, vault_idx], v_e[b_idx, vault_idx]

        scores = (
            torch.matmul(q_e, k_vault.transpose(-2, -1)) / (self.d_proj ** 0.5)
        ) * self.temp
        out_exact = torch.matmul(F.softmax(scores, dim=-1), v_vault).squeeze(1)

        return self.classifier(out_exact), gate_loss


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2.eval()

    sec_ids = [tokenizer.encode(" " + s)[0] for s in SECTORS]
    code_ids = [tokenizer.encode(" " + c)[0] for c in CODES]
    filler_ids = tokenizer.encode(
        " The system status report indicates normal power grid operation."
    )
    real_prefix = tokenizer.encode(" Urgent security vault")
    decoy_prefix = tokenizer.encode(" Old street address")
    query_prefix = tokenizer.encode(" Question: What is the security code for")
    vault_trigger_id = real_prefix[-1]

    print("Step 1/2: Extracting 12-Layer GPT-2 Surprisal on Dynamic State-Update Corpus...")
    torch.manual_seed(42)
    random.seed(42)

    upd_idx, upd_y = generate_state_update_batch(
        sec_ids=sec_ids,
        code_ids=code_ids,
        filler_ids=filler_ids,
        real_prefix=real_prefix,
        decoy_prefix=decoy_prefix,
        query_prefix=query_prefix,
        device=device,
        batch_size=600,
    )
    upd_surprisal = []

    with torch.no_grad():
        upd_x = gpt2.transformer.wte(upd_idx)
        for i in range(0, 600, 50):
            chunk = upd_idx[i : i + 50]
            logits = gpt2(chunk[:, :-1]).logits
            log_probs = F.log_softmax(logits, dim=-1)
            surp = -torch.gather(log_probs, -1, chunk[:, 1:].unsqueeze(-1)).squeeze(-1)
            upd_surprisal.append(surp)
            del logits, log_probs
        upd_surprisal = torch.cat(upd_surprisal, dim=0)

    print(
        f"Extraction Done in {time.time() - t0:.1f}s! "
        f"Seq Len: {upd_idx.shape[1]} tokens | 12 Real Passkeys -> 8 Vault Slots\n"
    )

    print("Step 2/2: Training & Evaluating Vault Modes...")
    for mode in ["naive_gpt2_surprisal", "v19_static_vault", "v20_delta_vault"]:
        torch.manual_seed(42)
        adapter = DeltaOverwriteVault(
            num_codes=len(code_ids),
            vault_trigger_id=vault_trigger_id,
            vault_slots=8,
            mode=mode,
        ).to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=4e-3)

        for _ in range(450):
            b = torch.randint(0, 480, (32,), device=device)
            preds, g_loss = adapter(upd_idx[b], upd_x[b], upd_surprisal[b])
            loss = F.cross_entropy(preds, upd_y[b]) + 0.5 * g_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        adapter.eval()
        with torch.no_grad():
            preds, _ = adapter(upd_idx[480:], upd_x[480:], upd_surprisal[480:])
            acc = (preds.argmax(dim=-1) == upd_y[480:]).float().mean().item() * 100
            print(f"{mode:<21} | Updated-Passkey Recall: {acc:5.1f}%")


if __name__ == "__main__":
    main()
      
