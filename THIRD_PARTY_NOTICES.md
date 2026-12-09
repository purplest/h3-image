# Third-party notices

The h3-image GPU runtime (`src/gpu/gpu.h`, `src/gpu/gpu.m`,
`src/gpu/shaders.metal`) — and, as the rebuild proceeds, the tokenizer,
Qwen3-VL encoder, vision tower, VAE encoder and DiT block code — are
derived from **h3.c** commit `8974cc0` (MIT, Salvatore Sanfilippo), with
`h3_`/`H3_` prefixes renamed to `h3i_`/`H3I_` and extended with the
h3-image additions (GGUF dequant convert, Neural Engine handoff). See
SPEC.md §1.8.

The rectangular Morton decoder and the dynamic symmetric int8 quantization /
Metal 4 TensorOps scheduling design in the Metal shaders are adapted from
ccv's Metal FlashAttention `NAMatMulKernel` and `NAInt8MatMulKernel`,
distributed under the following BSD-3-Clause license:

Copyright (c) 2010, Liu Liu
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the authors nor the names of its contributors may be
  used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

GGUF dequantization formats (`src/weights/gguf.c` and the GPU convert
kernels) are ported from **ggml** (MIT, the ggml authors).

**diffusers** (`transformer_minimax_h3_image.py`,
`autoencoder_kl_minimax_h3_image.py`, the `minimax_h3_image` modular
pipeline) and **stable-diffusion.cpp** (`minimax_h3.hpp`) were used as math
references only; no code was copied from them (SPEC.md §1.8).