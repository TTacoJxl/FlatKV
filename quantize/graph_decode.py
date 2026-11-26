"""CUDA-graph decoding for the (fast-eval) FlatKV models.

The fake-quantized decode step is launch-bound: one new token per step, but
thousands of small kernels across 36 layers. This captures a whole decode step
(model forward with a StaticCache) into one CUDA graph and replays it, so the
per-token cost becomes the GPU time of those kernels instead of their Python /
launch overhead.

    dec = GraphDecoder(model, max_cache_len=prompt_len + max_new_tokens)
    out_ids = dec.generate(input_ids, max_new_tokens=..., eos_token_id=[...])

Prefill runs eagerly (same code as before). Sampling (temperature / top-k /
top-p) is done outside the graph on the replayed logits, so greedy and sampled
decoding are both supported.

Numerics: graph replay runs exactly the kernels of the eager static-cache step
(use_graph=False gives that eager step, bit-identical). Relative to HF
generate() with a DynamicCache, attention runs over the padded static buffer
(masked slots), which can change fp16 rounding slightly.
"""
import torch
from transformers import StaticCache


class GraphDecoder:
    def __init__(self, model, max_cache_len, use_graph=True, dtype=None, batch_size=1):
        self.model = model
        p = next(model.parameters())
        self.device = p.device
        self.dtype = dtype or p.dtype
        self.max_cache_len = int(max_cache_len)
        self.use_graph = use_graph
        self.B = int(batch_size)
        self.cache = StaticCache(config=model.config, max_batch_size=self.B, max_cache_len=self.max_cache_len,
                                 device=self.device, dtype=self.dtype)
        self.ids = torch.zeros(self.B, 1, dtype=torch.long, device=self.device)
        self.pos = torch.zeros(self.B, 1, dtype=torch.long, device=self.device)
        self.cpos = torch.zeros(1, dtype=torch.long, device=self.device)
        self.graphs = {}   # kv bucket length -> (graph, static logits)
        self.attn = [m for m in model.modules() if hasattr(m, "prepare_fast_eval") and hasattr(m, "kv_limit")]
        b, self.buckets = 1024, []
        while b < self.max_cache_len:
            self.buckets.append(b)
            b *= 2
        self.buckets.append(self.max_cache_len)

    def _set_limit(self, lim):
        for m in self.attn:
            m.kv_limit = lim

    def _bucket(self, need):
        for b in self.buckets:
            if need <= b:
                return b
        return self.max_cache_len

    @torch.no_grad()
    def _step(self):
        out = self.model(input_ids=self.ids, position_ids=self.pos, cache_position=self.cpos,
                         past_key_values=self.cache, use_cache=True)
        return out.logits[:, -1, :]

    def _host_flags(self):
        # 0-dim flag tensors tested with `if not self.init_duquant_params` in forward(); on the GPU
        # each test is a device->host sync, which is illegal during capture. Same values, kept on CPU.
        for m in self.model.modules():
            for name in ("init_duquant_params", "is_eval1", "is_eval2"):
                t = getattr(m, name, None)
                if torch.is_tensor(t) and t.is_cuda and t.numel() == 1:
                    setattr(m, name, t.detach().cpu())

    @torch.no_grad()
    def _capture(self):
        """One graph per kv-length bucket: attention only reads the first `bucket` cache slots,
        so short contexts don't pay for the whole static buffer."""
        self._host_flags()
        # a dummy prefill sizes the per-layer key_mean buffers to this batch size; later prefills
        # copy_ into them, so the graphs (which read those buffers) see each prompt's centre
        self.model(input_ids=torch.zeros(self.B, 2, dtype=torch.long, device=self.device),
                   past_key_values=self.cache, use_cache=True,
                   cache_position=torch.arange(2, device=self.device), logits_to_keep=1)
        # warm-up / capture write into the last slot only (never read before it is overwritten)
        self.cpos.fill_(self.max_cache_len - 1)
        self.pos.fill_(self.max_cache_len - 1)
        try:
            for b in self.buckets:
                self._set_limit(b)
                s = torch.cuda.Stream(self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._step()
                torch.cuda.current_stream(self.device).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    logits = self._step()
                self.graphs[b] = (g, logits)
        finally:
            self._set_limit(None)
        self.cache.reset()

    @staticmethod
    def _pick(logits, do_sample, temperature, top_k, top_p, generator):
        """Greedy, or HF-style sampling: temperature -> top-k -> top-p -> multinomial (per row)."""
        if not do_sample:
            return logits.argmax(dim=-1)
        logits = logits.float() / max(temperature, 1e-6)
        if top_k and 0 < top_k < logits.shape[-1]:
            vals, idx = torch.topk(logits, top_k, dim=-1)          # sorted descending
        else:
            vals, idx = torch.sort(logits, dim=-1, descending=True)
        if top_p is not None and top_p < 1.0:
            p = vals.softmax(-1)
            remove = (p.cumsum(-1) - p) > top_p                     # keep the token that crosses top_p
            vals = vals.masked_fill(remove, float("-inf"))
        choice = torch.multinomial(vals.softmax(-1), 1, generator=generator)
        return idx.gather(-1, choice).squeeze(-1)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, eos_token_id=None, do_sample=False,
                 temperature=1.0, top_k=0, top_p=1.0, generator=None):
        """Batch size 1. Returns a 1-D LongTensor of generated token ids (EOS included if hit)."""
        assert self.B == 1, "use generate_batch() for batch_size > 1"
        return torch.tensor(self.generate_batch(input_ids, max_new_tokens, eos_token_id, do_sample,
                                                temperature, top_k, top_p, generator)[0], dtype=torch.long)

    @torch.no_grad()
    def generate_batch(self, input_ids, max_new_tokens, eos_token_id=None, do_sample=False,
                       temperature=1.0, top_k=0, top_p=1.0, generator=None):
        """Decode batch_size samples of the same prompt (input_ids: (1, L)) in one batch.
        Rows are independent; a row stops at its first EOS (kept), the batch stops when all have.
        Returns a list of batch_size lists of token ids."""
        assert input_ids.shape[0] == 1, "one prompt; it is repeated batch_size times"
        L = input_ids.shape[1]
        if L + max_new_tokens > self.max_cache_len:
            raise ValueError(f"prompt {L} + max_new_tokens {max_new_tokens} > max_cache_len {self.max_cache_len}")
        eos = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id or [])
        eos_t = torch.tensor(eos or [-1], device=self.device)
        if self.use_graph and not self.graphs:
            self._capture()
        self.cache.reset()
        out = self.model(input_ids=input_ids.to(self.device).expand(self.B, L), past_key_values=self.cache,
                         use_cache=True, cache_position=torch.arange(L, device=self.device), logits_to_keep=1)
        logits = out.logits[:, -1, :]
        del out
        buf = torch.full((self.B, max_new_tokens), -1, dtype=torch.long, device=self.device)
        done = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        n = 0
        for i in range(max_new_tokens):
            nxt = self._pick(logits, do_sample, temperature, top_k, top_p, generator).view(-1)
            buf[:, i] = torch.where(done, torch.full_like(nxt, -1), nxt)
            done |= torch.isin(nxt, eos_t)
            n = i + 1
            if i == max_new_tokens - 1 or ((i & 7) == 7 and bool(done.all())):
                break
            self.ids.copy_(nxt.view(self.B, 1))
            self.pos.fill_(L + i)
            self.cpos.fill_(L + i)
            b = self._bucket(L + i + 1)
            if self.use_graph:
                g, logits = self.graphs[b]
                g.replay()
            else:
                self._set_limit(b)
                try:
                    logits = self._step()
                finally:
                    self._set_limit(None)
        rows = buf[:, :n].tolist()
        res = []
        for r in rows:
            toks = []
            for t in r:
                if t < 0:
                    break
                toks.append(t)
                if t in eos:
                    break
            res.append(toks)
        return res
