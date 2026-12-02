"""Synthetic MaxSim inference and training shapes, kernel against `layers._reference`."""

import torch
from kernels.benchmark import Benchmark


class MaxSimBenchmark(Benchmark):
    seed = 11

    def _tensors(self, dtype, queries, documents, query_tokens, document_tokens, dim=96):
        a = torch.nn.functional.normalize(torch.randn(queries, query_tokens, dim, device=self.device), dim=-1).to(dtype)
        b = torch.nn.functional.normalize(torch.randn(documents, document_tokens, dim, device=self.device), dim=-1).to(
            dtype
        )
        am = torch.ones(queries, query_tokens, dtype=torch.bool, device=self.device)
        bm = torch.ones(documents, document_tokens, dtype=torch.bool, device=self.device)
        am[:, -1] = False
        bm[0, ::3] = False
        return a, b, am, bm

    def _score(self):
        self.out = self.kernel.layers.MaxSim()(self.a, self.b, self.am, self.bm)

    def _reference(self):
        return self.kernel.layers._reference(self.a.float(), self.b.float(), self.am, self.bm, False)

    def _forward_backward(self):
        self.out = self.kernel.layers.MaxSim()(self.a, self.b, self.am, self.bm)
        torch.autograd.grad(self.out.sum(), (self.a, self.b))

    def _reference_forward_backward(self):
        out = self.kernel.layers._reference(self.a, self.b, self.am, self.bm, False)
        torch.autograd.grad(out.sum(), (self.a, self.b))
        return out

    def setup_q1_n100(self):
        self.a, self.b, self.am, self.bm = self._tensors(torch.float16, 1, 100, 32, 180)

    def benchmark_q1_n100(self):
        self._score()

    def verify_q1_n100(self):
        return self._reference()

    def setup_q1_n1000(self):
        self.a, self.b, self.am, self.bm = self._tensors(torch.float16, 1, 1000, 32, 180)

    def benchmark_q1_n1000(self):
        self._score()

    def verify_q1_n1000(self):
        return self._reference()

    def setup_q16_n1000(self):
        self.a, self.b, self.am, self.bm = self._tensors(torch.float16, 16, 1000, 32, 180)

    def benchmark_q16_n1000(self):
        self._score()

    def verify_q16_n1000(self):
        return self._reference()

    def setup_q16_n10000(self):
        self.a, self.b, self.am, self.bm = self._tensors(torch.float16, 16, 10000, 32, 180)

    def benchmark_q16_n10000(self):
        self._score()

    def verify_q16_n10000(self):
        return self._reference()

    def setup_q4_n2000_l512(self):
        self.a, self.b, self.am, self.bm = self._tensors(torch.float16, 4, 2000, 32, 512)

    def benchmark_q4_n2000_l512(self):
        self._score()

    def verify_q4_n2000_l512(self):
        return self._reference()

    def setup_train_q32_n32(self):
        a, b, self.am, self.bm = self._tensors(torch.float32, 32, 32, 32, 190, dim=128)
        self.a, self.b = a.requires_grad_(), b.requires_grad_()

    def benchmark_train_q32_n32(self):
        self._forward_backward()

    def verify_train_q32_n32(self):
        return self._reference_forward_backward()

    def setup_train_q32_n256(self):
        a, b, self.am, self.bm = self._tensors(torch.float32, 32, 256, 32, 220, dim=128)
        self.a, self.b = a.requires_grad_(), b.requires_grad_()

    def benchmark_train_q32_n256(self):
        self._forward_backward()

    def verify_train_q32_n256(self):
        return self._reference_forward_backward()
