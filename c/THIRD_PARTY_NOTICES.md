# Third-party notices

Code in this directory adapted from third-party projects.

## Project Maya

https://github.com/mw00/project-maya (commit fc4a64c), MIT License (text below).

| Taken from | Into | What |
| --- | --- | --- |
| src/ds4/ds4_store.hpp, `ExpertStore::ask` / `victim` (lfu heat) | deepseek_v4.c, `coli_v4_heat_tick`, `coli_v4_gpu_expert_heat_decay` (`V4_HEAT_DECAY`) | a layer's expert heats multiplied by a decay every N routings of the layer; here applied to the live VRAM promotion counts, the decay deferred to a once-per-forward tick |
| src/ds4/ds4_store.hpp, `ExpertStore::victim` (lfu: lowest heat, oldest of equals) | deepseek_v4.c, `hot_oldest_victim` (`V4_HEAT_RAM=1`) | the RAM slot that gives way, by the same decayed heat |

```
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
