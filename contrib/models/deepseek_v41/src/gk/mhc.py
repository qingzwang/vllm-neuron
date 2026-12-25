# SPDX-License-Identifier: Apache-2.0
"""Single-pass mHC on residual tiles (hc_mult = 4 streams, Sinkhorn-normalized comb).

Stream tiles are ``[P_MAX, T, H1]`` (``tile[p, t, j] = rows[t, p * H1 + j]``), held whole on both LNC programs
Per sublayer (inference/model.py Block.hc_mixes / hc_pre / hc_post, kernel.hc_split_sinkhorn):

    flat  = concat_s streams_s   [T, n H] fp32
    mixes = (flat @ fn^T) * rsqrt(mean(flat^2) + eps)                    [T, R], R = (2 + n) n = 24
    g     = mixes * scale_row + base                                       (affine row 0 = scale, row 1 = base)
    pre_s  = sigmoid(g_s) + hc_eps                                         s < n
    post_s = 2 sigmoid(g_{n+s})
    comb   = softmax_k(g_{2n + j n + k}) + hc_eps ;  comb /= colsum + hc_eps ;
             (iters - 1) x { comb /= rowsum + hc_eps ; comb /= colsum + hc_eps }      [T, n(j), n(k)]
    sublayer input  x = sum_s pre'_s streams_s   with pre' from the PREVIOUS sublayer's mixer (lagged)
    sublayer output new_k = post_k delta + sum_j comb[j, k] streams_j

Every partition computes identical mixer values (the cross-partition sums are a ones-matmul broadcast), so the
mixing needs no lane exchange.
"""


import nki.isa as nisa
import nki.language as nl

P_MAX = 128
HC = 4
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}


def load_mixer_weights(fn: nl.NkiTensor, affine: nl.NkiTensor, n: int, h1: int):
    """fn ``[R, n H]`` fp32, affine ``[2, R]`` fp32 -> SBUF (fnt [P, R, n, H1], aff [P, 2, R]) (DMAs issued now)."""
    R, W = fn.shape
    H = W // n
    fnt = nl.ndarray((P_MAX, R, n, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fnt, src=fn.ap(pattern=[[h1, P_MAX], [W, R], [H, n], [1, h1]], offset=0), **_STATIC_DMA)
    aff = nl.ndarray((P_MAX, 2, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=aff, src=affine.ap(pattern=[[0, P_MAX], [R, 2], [1, R]], offset=0), **_STATIC_DMA)
    return fnt, aff


def mixes_sf(sf, fnt, aff, rms_eps: float):
    """g [P, T, R] fp32 from the fp32 stream copies sf [P, T, n, H1] and load_mixer_weights' tiles."""
    _, T, n, h1 = sf.shape
    _, R, _, _ = fnt.shape
    W = n * h1 * P_MAX
    part = nl.ndarray((P_MAX, T, 1 + R), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((P_MAX, n * h1), dtype=nl.float32, buffer=nl.sbuf)
    prod = nl.ndarray((P_MAX, R, n * h1), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(T):
        flat_t = sf[0:P_MAX, t, 0:n, 0:h1].reshape((P_MAX, n * h1))
        nisa.tensor_tensor(dst=sq, data1=flat_t, data2=flat_t, op=nl.multiply)
        nisa.tensor_reduce(dst=part[0:P_MAX, t, 0:1], op=nl.add, data=sq, axis=1)
        nisa.tensor_tensor(dst=prod, data1=fnt.reshape((P_MAX, R, n * h1)),
                           data2=flat_t.reshape((P_MAX, 1, n * h1)).broadcast(1, R), op=nl.multiply)
        nisa.tensor_reduce(dst=part[0:P_MAX, t, 1:1 + R], op=nl.add, data=prod, axis=2)
    ones = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    tot_ps = nl.ndarray((P_MAX, T * (1 + R)), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_ps, stationary=ones, moving=part.reshape((P_MAX, T * (1 + R))))
    tot = nl.ndarray((P_MAX, T, 1 + R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tot.reshape((P_MAX, T * (1 + R))), src=tot_ps)
    rinv = nl.ndarray((P_MAX, T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rinv, data=tot[0:P_MAX, 0:T, 0:1], op0=nl.multiply, operand0=1.0 / W, op1=nl.add,
                       operand1=rms_eps)
    nisa.activation(dst=rinv, op=nl.rsqrt, data=rinv)
    g = nl.ndarray((P_MAX, T, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g, data1=tot[0:P_MAX, 0:T, 1:1 + R], data2=rinv.broadcast(2, R), op=nl.multiply)
    for t in range(T):
        nisa.tensor_tensor(dst=g[0:P_MAX, t, 0:R], data1=g[0:P_MAX, t, 0:R], data2=aff[0:P_MAX, 0, 0:R],
                           op=nl.multiply)
        nisa.tensor_tensor(dst=g[0:P_MAX, t, 0:R], data1=g[0:P_MAX, t, 0:R], data2=aff[0:P_MAX, 1, 0:R], op=nl.add)
    return g


def _eps_tile(eps: float):
    t = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=t, value=eps)
    return t


def _recip_eps(x, eps_t):
    """x = 1 / (x + eps) in place, on the Scalar engine."""
    nisa.activation(dst=x, op=nl.reciprocal, data=x, bias=eps_t)


def _colsum_norm(c, T: int, n: int, eps_t):
    """c [P, T, n(j), n(k)] /= (sum_j c + eps) (in place): 1 reduce (over a transposed view) + reciprocal(x + eps)
    on the Scalar engine + 1 multiply. (GpSimd was 2.5 times slower.)"""
    cs = nl.ndarray((P_MAX, T, n, 1), dtype=nl.float32, buffer=nl.sbuf)
    cv = c.reshape((P_MAX, T * n * n)).ap(pattern=[[T * n * n, P_MAX], [n * n, T], [1, n], [n, n]], offset=0)
    nisa.tensor_reduce(dst=cs, op=nl.add, data=cv, axis=3, keepdims=True)
    _recip_eps(cs, eps_t)
    nisa.tensor_tensor(dst=c, data1=c, data2=cs.reshape((P_MAX, T, 1, n)).broadcast(2, n), op=nl.multiply)


def _rowsum_norm(c, T: int, n: int, eps_t):
    """c [P, T, n(j), n(k)] /= (sum_k c + eps) (in place)."""
    rs = nl.ndarray((P_MAX, T, n, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=c, axis=3, keepdims=True)
    _recip_eps(rs, eps_t)
    nisa.tensor_tensor(dst=c, data1=c, data2=rs.broadcast(3, n), op=nl.multiply)


def split_sinkhorn_gen(g, n: int, hc_eps: float, iters: int, chunk: int = 4):
    """split_sinkhorn as a generator (the same instructions in the same order), yielding after the softmax and
    after every ``chunk`` Sinkhorn iterations; returns (pre, post, comb) (StopIteration.value)."""
    _, T, R = g.shape
    pre = nl.ndarray((P_MAX, T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=pre, op=nl.sigmoid, data=g[0:P_MAX, 0:T, 0:n])
    nisa.tensor_scalar(dst=pre, data=pre, op0=nl.add, operand0=hc_eps)
    post = nl.ndarray((P_MAX, T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=post, op=nl.sigmoid, data=g[0:P_MAX, 0:T, n:2 * n])
    nisa.tensor_scalar(dst=post, data=post, op0=nl.multiply, operand0=2.0)
    comb = nl.ndarray((P_MAX, T, n, n), dtype=nl.float32, buffer=nl.sbuf)
    cf = comb.reshape((P_MAX, T * n, n))
    nisa.tensor_copy(dst=comb.reshape((P_MAX, T, n * n)), src=g[0:P_MAX, 0:T, 2 * n:2 * n + n * n])
    mx = nl.ndarray((P_MAX, T * n, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=cf, axis=2)
    nisa.tensor_tensor(dst=cf, data1=cf, data2=mx.broadcast(2, n), op=nl.subtract)
    nisa.activation(dst=cf, op=nl.exp, data=cf)
    zero_t, eps_t = _eps_tile(0.0), _eps_tile(hc_eps)
    _rowsum_norm(comb, T, n, zero_t)
    nisa.tensor_scalar(dst=cf, data=cf, op0=nl.add, operand0=hc_eps)
    _colsum_norm(comb, T, n, eps_t)
    yield
    for i in range(iters - 1):
        _rowsum_norm(comb, T, n, eps_t)
        _colsum_norm(comb, T, n, eps_t)
        if (i + 1) % chunk == 0:
            yield
    return pre, post, comb


def mixer_gen(sf, w, rms_eps: float, hc_eps: float, iters: int, chunk: int = 0):
    """mixer_from_sf as a generator: yields after mixes and between Sinkhorn chunks; returns (pre, post, comb)."""
    chunk = chunk or 4  # Sinkhorn iterations between yields
    g = mixes_sf(sf, w[0], w[1], rms_eps)
    yield
    return (yield from split_sinkhorn_gen(g, sf.shape[2], hc_eps, iters, chunk))


class Background:
    """Independent work (a generator) emitted piecewise into another phase's instruction stream (perf: fills the
    phase's engine idle time instead of running after it). step(): emit the next piece; finish(): the rest + result."""

    def __init__(self, gen):
        self._gen, self._done, self.result = gen, False, None

    def step(self):
        if not self._done:
            try:
                next(self._gen)
            except StopIteration as e:
                self._done, self.result = True, e.value

    def pieces(self, n: int):
        """A callable that emits the next n pieces."""
        def emit():
            for _ in range(n):
                self.step()
        return emit

    def finish(self):
        while not self._done:
            self.step()
        return self.result


def combine(sf, pre, dtype) -> nl.NkiTensor:
    """x = sum_s pre_s * streams_s (fp32 accumulate, rounded once to ``dtype``) -> tile [P, T, H1]."""
    _, T, n, h1 = sf.shape
    acc = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(T):
        for s in range(n):
            if s == 0:
                nisa.tensor_scalar(dst=acc[0:P_MAX, t, 0:h1], data=sf[0:P_MAX, t, s, 0:h1], op0=nl.multiply,
                                   operand0=pre[0:P_MAX, t, s:s + 1])
            else:
                nisa.scalar_tensor_tensor(dst=acc[0:P_MAX, t, 0:h1], data=sf[0:P_MAX, t, s, 0:h1], op0=nl.multiply,
                                          operand0=pre[0:P_MAX, t, s:s + 1], op1=nl.add,
                                          operand1=acc[0:P_MAX, t, 0:h1])
    x = nl.ndarray((P_MAX, T, h1), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x, src=acc)
    return x


def streams_fp32(tiles: list):
    """sf [P, T, n, H1] fp32 copy of the stream tiles (when no mixer is computed on them)."""
    n = len(tiles)
    _, T, h1 = tiles[0].shape
    sf = nl.ndarray((P_MAX, T, n, h1), dtype=nl.float32, buffer=nl.sbuf)
    for s in range(n):
        nisa.tensor_copy(dst=sf[0:P_MAX, 0:T, s, 0:h1], src=tiles[s])
    return sf


def post(sf, post_w, comb, delta) -> list:
    """new_k = post_k delta + sum_j comb[j, k] streams_j (fp32, one rounding) -> n bf16 stream tiles.
    sf: the sublayer's input streams (fp32 [P, T, n, H1]); delta: tile [P, T, H1]."""
    _, T, n, h1 = sf.shape
    df = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=delta)
    out = []
    for k in range(n):
        acc = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(T):
            nisa.tensor_scalar(dst=acc[0:P_MAX, t, 0:h1], data=df[0:P_MAX, t, 0:h1], op0=nl.multiply,
                               operand0=post_w[0:P_MAX, t, k:k + 1])
            for j in range(n):
                nisa.scalar_tensor_tensor(dst=acc[0:P_MAX, t, 0:h1], data=sf[0:P_MAX, t, j, 0:h1], op0=nl.multiply,
                                          operand0=comb[0:P_MAX, t, j, k:k + 1], op1=nl.add,
                                          operand1=acc[0:P_MAX, t, 0:h1])
        new = nl.ndarray((P_MAX, T, h1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=new, src=acc)
        out.append(new)
    return out


def mean_streams(sf, dtype) -> nl.NkiTensor:
    """mean over the n streams (DSpark's target hidden: h.mean(dim=2)) -> tile [P, T, H1]."""
    _, T, n, h1 = sf.shape
    acc = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=sf[0:P_MAX, 0:T, 0, 0:h1], data2=sf[0:P_MAX, 0:T, 1, 0:h1], op=nl.add)
    for s in range(2, n):
        nisa.tensor_tensor(dst=acc, data1=acc, data2=sf[0:P_MAX, 0:T, s, 0:h1], op=nl.add)
    x = nl.ndarray((P_MAX, T, h1), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x, data=acc, op0=nl.multiply, operand0=1.0 / n)
    return x
