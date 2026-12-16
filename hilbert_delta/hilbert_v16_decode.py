"""Single-stream v16 decoding. Only Psi carries context, plus the token being consumed."""
import math
import torch
from torch.nn import functional as F


class HilbertV16Decoder:
    """GPU-resident sampling for a fixed checkpoint. Use a dedicated eval model.

    The caller supplies the last observed symbol separately. Psi represents the
    prefix before that symbol, exactly as in the training model's shifted input.
    """

    @torch.no_grad()
    def __init__(self, model, temperature=.78, top_k=40, capture=True):
        self.model = model.eval()
        io = model.io
        if model.core.use_retina or not hasattr(model, "drive") or model.drive.out_features != 4*model.core.d_hilbert:
            raise ValueError("Requires v16 with no retina")
        if io.in_doc_copy or io.same_concept_mem or not io.fast_ortho_head or io.leaf_detail_experts is not None:
            raise ValueError("Unsupported leaf configuration")
        if not (0 < temperature and 1 <= top_k <= io.C):
            raise ValueError("Invalid temperature or top_k")
        self.temp, self.k = temperature, top_k
        self.dev = model.drive.weight.device
        self.leaf = io.materialize_all_leaf_keys(chunk=131072).bfloat16()
        self.table = model.core._unit_concept_table()
        self.out_table = self.table.bfloat16()
        # Explicit BF16 linear weights persist throughout graph replay. Leave
        # input embeddings, additive biases outside the MLPs, and Psi in FP32.
        for layer in model.modules():
            if isinstance(layer,torch.nn.Linear):
                layer.bfloat16()
        self.psi = model._init_psi_bounded(1).contiguous()
        self.token = torch.tensor([[io.bos_id, io.bos_id]],device=self.dev)
        self.mode = torch.tensor([[6,6]],device=self.dev)
        self.graph = None
        if capture:
            self._capture()

    def _prediction(self):
        m = self.model
        e, _, x, pd = m._embed_128k(self.token,modes=self.mode,E_hat=self.table)
        dh,r,hd,prev,state,*_ = m._encode_from_embeds(
            e[:,1:],None,x[:,1:],pd[:,1:],init_state=self.psi,return_telemetry=False)
        logits = m.core.compute_delta_distance_logits(dh,r,E_hat=self.out_table)[0,:,:m.io.C]
        return logits,hd[:,0],prev[:,0],state

    def _leaf_logits(self, c, hd, prev):
        io = self.model.io
        emb = io.emb_concept(c).to(hd.dtype)
        u,g = io.det_ctx_w13(torch.cat([hd,emb,prev.to(hd.dtype)],dim=-1)).chunk(2,-1)
        query = io.det_ctx_norm(io.det_ctx_w2(F.silu(u)*g)).float()
        ids = io.cluster_members[c]
        logits = torch.bmm(self.leaf[ids].float(),query.unsqueeze(-1)).squeeze(-1) / math.sqrt(io.d_leaf)
        logits = logits + io.leaf_log_prior[ids] + io.leaf_out_b[ids]
        if io.softcap>0:
            logits = io.softcap*torch.tanh(logits/io.softcap)
        return logits.masked_fill(~io.cluster_valid[c],-torch.inf)

    def _mode_logits(self,t,hd,prev):
        io = self.model.io
        dtype = hd.dtype
        raw = torch.cat([hd,io.emb_concept(io.leaf_to_concept[t]).to(dtype),prev.to(dtype),
                         io.leaf_ortho8[t].to(dtype),io._tok_id_vec(t,dtype)],dim=-1)
        u,g = io.ortho_w13(raw).chunk(2,-1)
        logits = io.ortho_w2(F.silu(u)*g).float()+io.ortho_logprior[t]+io.ortho_tok_delta[t]
        if io.softcap>0:
            logits = io.softcap*torch.tanh(logits/io.softcap)
        return logits.masked_fill(~io.ortho_valid_mask[io.ortho_types[t]],-torch.inf)

    def _draw(self,logits):
        # Exponential race in log space. No synchronization for CPU sampling.
        return (logits.float()/self.temp-torch.empty_like(logits,dtype=torch.float32).exponential_().log()).argmax(-1)

    @torch.no_grad()
    def step(self):
        io = self.model.io
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            scores,hd,prev,state = self._prediction()
            vals,ids = scores.topk(self.k,dim=-1)
            c = ids[0,self._draw(vals)]
            slot = self._draw(self._leaf_logits(c,hd,prev))
            t = io.cluster_members[c,slot]
            mode = self._draw(self._mode_logits(t,hd,prev))
            mode = torch.where(io.ortho_types[t]==0,0,mode)
        self.psi.copy_(state)
        self.token[:,0].copy_(t)
        self.mode[:,0].copy_(mode)

    @torch.no_grad()
    def _capture(self):
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.step()
        self.reset()

    @torch.no_grad()
    def reset(self, state=None, token=None, mode=6):
        self.psi.copy_(self.model._init_psi_bounded(1) if state is None else state)
        self.token[:,0].fill_(self.model.io.bos_id if token is None else token)
        self.mode[:,0].fill_(mode)

    @torch.no_grad()
    def generate(self,n):
        out = torch.empty((n,2),dtype=torch.long,device=self.dev)
        for i in range(n):
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()
            out[i,:1].copy_(self.token[:,0])
            out[i,1:].copy_(self.mode[:,0])
        return out
