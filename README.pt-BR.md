<p align="center">
  <img src="assets/colibri-logo.svg" width="560" alt="colibrì: motor minúsculo, modelo imenso">
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><img src="https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb" alt="Website"></a>
  <a href="https://github.com/JustVugg/colibri/releases"><img src="https://img.shields.io/github/v/release/JustVugg/colibri?color=2ea043" alt="Última versão"></a>
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><b>Website</b></a> ·
  <a href="https://discord.gg/RXV83nSZdk"><b>Discord</b></a> ·
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · Português (Brasil) · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

**Motor minúsculo, modelo imenso.** O colibri roda modelos abertos muito grandes
na máquina que você já tem. Um modelo de mistura de especialistas com centenas de
bilhões de parâmetros usa apenas uma pequena parte de si mesmo para cada token;
por isso o colibri mantém essa parte na RAM e lê o resto — os especialistas — do
disco, quando o modelo os pede. C puro, um arquivo por família de modelos, sem
necessidade de GPU.

Treze motores rodam hoje. Dez são para modelos de linguagem: **GLM-5.2/5.3** (que
também roda o **Mistral-Large-4**), **GLM-5.3-Flash**, **Inkling**, **Kimi K3** (e K3.1 Pro),
**DeepSeek V4 Flash**, **DeepSeek V4.1 Flash**, **MiMo-V2.6 Flash** (e Pro),
**Qwen3.8-Flash-Next**, **Qwen3.6** (que também roda o Qwen3-Coder, o denso
Qwen3.8-27B, o **Flint**, o **Muse Spark Open** e o **LFM3-VL**) e **OLMoE**. Um
desenha figuras: **Qwen-Image-2.1**. Dois respondem decisões: **Laya** e
**GLiNER2.5-Decide**, com um terceiro modelo de decisão, **Clef**, no motor
Qwen3.6. Os modelos de linguagem também rodam a partir dos arquivos GGUF já
publicados, lidos como são ([GGUF](docs/gguf.md)), na CPU, em qualquer GPU via
Vulkan e em placas NVIDIA via CUDA. [Qual escolher para a minha máquina](#which-model-for-my-machine)

```
$ ./coli chat
  colibri v2.5.0 · GLM-5.2 · 744B MoE · int4 · streaming CPU
  ✓ ready in 32s · resident 9.9 GB
  › ciao!
  ◆ Ciao! Come posso aiutarti oggi?
```

<p align="center">
  <a href="https://www.buymeacoffee.com/justvugg"><img src="https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff" alt="Buy me a coffee" height="40"></a>
  <br>
  <sub>O colibri é gratuito e de código aberto. Se ele conquistou um lugar na sua máquina, um café ajuda a pagar o próximo motor e o próximo ganho de velocidade.</sub>
</p>

<a id="get-started"></a>
<a id="the-one-step-way"></a>

## Comece em um único passo

Você precisa de um computador com **pelo menos 8 GB de RAM** (16 GB ou mais é
melhor), **22 GB livres no disco** para o menor modelo, e conexão com a internet.
A placa de vídeo é opcional.

**Windows**

1. Nesta página, clique em **Code**, depois em **Download ZIP**, e descompacte.
2. Dê um duplo clique em **`START-HERE.bat`** na pasta descompactada. Se o Python
   não estiver instalado, ele oferece para instalar para você.

**Linux** (Ubuntu e Debian; outras distribuições têm os mesmos pacotes com outros
nomes)

```bash
sudo apt install git python3 build-essential
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

**macOS** (com [Homebrew](https://brew.sh))

```bash
xcode-select --install
brew install libomp git python
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

Você responde a uma pergunta — qual modelo — e o Enter aceita a recomendação.
Então a configuração:

1. **examina a sua máquina**: RAM, disco livre, CPU e GPUs;
2. **recomenda o modelo que roda melhor ali**: mede a largura de banda da sua RAM
   (dois segundos), lê a memória e a largura de banda de cada placa e o tipo de
   disco, e estima a velocidade de decodificação de cada modelo no backend que ele
   usaria (tudo na placa, metade na placa e metade na RAM, na RAM, ou transmitindo
   do disco). O padrão é o mais capaz que decodifica com fluidez, e o menu mostra a
   estimativa de cada um;
3. **obtém o motor**: ele é compilado para a sua máquina quando há um compilador;
   caso contrário, baixa o já compilado, que roda na CPU e, no Linux e no Windows,
   também numa GPU Vulkan. Ele compila para a sua GPU quando isso compensa: CUDA
   para placa NVIDIA no Linux, quando o kit CUDA está instalado; senão, Vulkan.
   Numa GPU dedicada ele sempre compila; numa GPU integrada, que compartilha a RAM
   da CPU, só para os modelos medidos como mais rápidos ali (Qwen3.6, Qwen3-Coder
   e Qwen3.8-Flash-Next). Se faltar algum pacote, ele imprime o comando exato para
   instalar e segue na CPU; rode a configuração de novo depois e ele recompila
   para a GPU;
4. **baixa o modelo**, com progresso e retomada: pare quando quiser, rode de novo
   e ele continua de onde parou;
5. **inicia o colibri e abre o chat** no seu navegador, e imprime os endereços
   que outras aplicações podem usar:

```
Starting colibri
  Browser:             http://127.0.0.1:8000/
  OpenAI base URL:     http://127.0.0.1:8000/v1
  Anthropic base URL:  http://127.0.0.1:8000
  stop: press Ctrl+C here (or close this window)
```

**Na próxima vez**, rode `START-HERE.bat` ou `./start-here.sh` de novo: o colibri
inicia direto, sem download e sem compilação. `c/coli status` mostra o que está
instalado e se está rodando, e `c/coli stop` o encerra (`c\coli.cmd status` e
`c\coli.cmd stop` no Windows).

As opções vêm depois de `./start-here.sh` ou `START-HERE.bat`:

| Opção | O que faz |
|---|---|
| `--list` | todos os modelos confrontados com esta máquina, e por que um não cabe |
| `--model ID` | instala aquele modelo (os ids estão em [the tables below](#which-model-for-my-machine)) |
| `--yes` | sem perguntas: aceite a recomendação |
| `--dir DIR` | coloca os modelos em outro disco (padrão `~/colibri-models`) |
| `--backend vulkan`, `cuda` ou `cpu` | escolha você mesmo a compilação do motor; `--no-gpu` é `--backend cpu` |
| `--model-dir DIR` | usa um modelo que você já baixou |
| `--reconfigure` | escolhe outro modelo |

O que cada etapa faz, em detalhe: [docs/quickstart.md](docs/quickstart.md#the-one-step-way).

### Se algo der errado

| O que você vê | O que fazer |
|---|---|
| parou durante o download | rode o mesmo comando de novo: ele retoma a partir dos bytes que já estão no disco |
| `to use the GPU through ..., first run: <command>` | rode aquele comando e depois a configuração de novo: ela recompila para a GPU e não baixa nada outra vez |
| `the ... build failed`, por exemplo `Unsupported gpu architecture`, quando o kit CUDA instalado não suporta mais a placa | a configuração confere o kit contra a placa antes e escolhe Vulkan por conta própria, dizendo o motivo; se uma compilação ainda falhar, ela oferece a próxima (Vulkan, depois a CPU). `./start-here.sh --backend vulkan` força o Vulkan; `--no-gpu` fica na CPU |
| `needs N GB free for the download` | `--dir` com uma pasta num disco maior |
| no WSL, a pasta do modelo fica em `/mnt/c` | mantenha-a no disco do Linux (o padrão, `~/colibri-models`): o `/mnt/c` é muitas vezes mais lento |
| você atualizou o checkout (`git pull`) | rode `./start-here.sh` de novo: ele recompila o motor quando as fontes mudaram e então o inicia |
| qualquer outra coisa | `c/coli logs -n 50` mostra o log de um servidor iniciado em segundo plano (um iniciado em primeiro plano imprime no próprio terminal) e `c/coli logs --install` o da configuração; abra uma [issue](https://github.com/JustVugg/colibri/issues) com as últimas linhas que a configuração imprimiu |

### Deixe o seu assistente de IA configurar

Se você usa um assistente de programação com IA, ele pode fazer tudo isso por
você. Peça:

> Configure o colibri nesta máquina seguindo docs/AI_SETUP.md de https://github.com/JustVugg/colibri

O [docs/AI_SETUP.md](docs/AI_SETUP.md) dá ao assistente cada etapa como um comando
com resultado legível por máquina, e manda perguntar antes de baixar um modelo ou
instalar um pacote do sistema. Assistentes que falam o Model Context Protocol
podem usar o servidor MCP do colibri: `coli mcp` oferece ferramentas para detectar
o hardware, recomendar um modelo, instalar, iniciar, parar e verificar
([docs/MCP_SERVER.md](docs/MCP_SERVER.md)).

### Ou manualmente

Para escolher cada etapa você mesmo (uma versão já compilada ou uma compilação a
partir do código, qualquer modelo das tabelas abaixo, e então `coli chat`,
`coli web` ou `coli serve`), veja [Install by hand](#install-by-hand), ou o
[Guia de Início Rápido](docs/quickstart.md), com cada plataforma passo a passo.

## O que é o colibri, e por quê

Um modelo de mistura de especialistas é enorme em disco e pequeno por token. O
GLM-5.2 tem 744 bilhões de parâmetros, usa cerca de 40 bilhões para cada token, e
apenas cerca de 11 GB desses mudam de um token para o outro: os especialistas
roteados.

<p align="center">
  <img src="docs/media/sparse.png" width="880" alt="apenas cerca de 5,4% dos parâmetros ficam ativos por token">
</p>

Portanto o modelo não precisa caber na memória rápida; ele precisa ser
**posicionado**. A parte densa (atenção, especialistas compartilhados,
embeddings) fica na RAM. Os especialistas roteados ficam no disco e são lidos
quando o roteador os pede, através de um cache que aprende quais especialistas o
seu trabalho usa. Uma GPU, quando existe, guarda os especialistas mais quentes e
as camadas densas. Onde um peso fica muda a rapidez com que a resposta chega, não
quais pesos nem quais decisões do roteador a produzem.

Por quê: para rodar modelos desse porte no hardware que as pessoas já possuem,
para vê-los trabalhar (o mapa de especialistas do chat mostra cada especialista no momento em que é
acionado) e para manter o motor pequeno o bastante para que qualquer pessoa possa
medi-lo e torná-lo mais rápido. O colibri é também uma plataforma aberta de
pesquisa: uma otimização ganha o seu lugar com uma medição ponta a ponta
reproduzível, e a política padrão nunca altera em silêncio a precisão do modelo
nem a semântica do roteador. Menos memória rápida pode custar velocidade; não pode
redefinir o modelo sem avisar. [How it works](#how-it-works) tem os detalhes.

<a id="which-model-for-my-machine"></a>

## Qual modelo para a minha máquina

A configuração estima a que velocidade cada modelo decodifica na sua máquina
([`c/model_fit.py`](c/model_fit.py): os bytes que um token lê divididos pela largura
de banda que os serve, mais um custo por camada, ajustado às velocidades medidas
abaixo) e recomenda o mais capaz que decodifica com fluidez, a 20 tok/s ou mais; os
mais lentos valem menos quanto mais ficam abaixo, e um que transmite especialistas
do disco conta pela metade da estimativa. `./start-here.sh --list` mostra todos com
as estimativas para a sua máquina. As tabelas seguem o próprio catálogo da
configuração ([`c/setup_catalog.py`](c/setup_catalog.py)); os downloads são os
tamanhos que o Hugging Face informa para cada repositório.

- **RAM** são dois números: abaixo do primeiro o modelo não inicia; a partir do
  segundo ele roda conforme medido.
- **GPU** é o que a configuração consegue compilar para aquele motor
  ([GPUs](#gpus)). *Integrada também* quer dizer que ele também usa uma GPU
  integrada, onde esses motores foram medidos como mais rápidos; os outros usam
  apenas uma GPU dedicada.
- **Medido** é o que foi cronometrado na máquina indicada: a velocidade de
  decodificação, para os modelos de chat. As letras são as máquinas listadas
  abaixo das tabelas. Em branco significa que ninguém mediu ainda.

**Modelos pequenos, que rodam a partir da RAM**

| Modelo | `--model` | Download | RAM | GPU | Medido |
|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B**: chat com raciocínio e ferramentas | `qwen36-35b` | 23 GB | 10 / 20 GB | CUDA, Vulkan (integrada também) | 6,0 tok/s na CPU, 9,9 com Vulkan na GPU integrada (A); 30,0 com CUDA (C) |
| Qwen3-Coder-30B-A3B: código e chamadas de ferramentas, sem raciocínio | `qwen3-coder-30b` | 19 GB | 8 / 18 GB | CUDA, Vulkan (integrada também) | 8,5-9,6 tok/s com todos os especialistas na RAM, 5,1 com 32 por camada (A, CPU) |
| **Inkling-2-Mini** UD-Q4_K_XL: chat, figuras e ferramentas, Apache 2,0 (GGUF da unsloth) | `inkling2-mini` | 18 GB | 6 / 21 GB | CUDA, Vulkan | 40,9-41,1 tok/s com CUDA, 39,2-39,4 com Vulkan, 8,0-8,1 na CPU (D) |
| Inkling-2-Mini UD-IQ2_XXS: o mesmo com especialistas de 2 bits, para 8 a 16 GB | `inkling2-mini-iq2` | 9 GB | 4 / 12 GB | CUDA, Vulkan | 46,3-46,5 tok/s com CUDA, 46,0-46,2 com Vulkan, 8,4 na CPU (D) |
| **Qwen-Image-2.1**: texto para figura, licença não comercial; com menos RAM, [os seus GGUF](docs/qwen-image.md#gguf-unsloth): 10 GB em disco, pico de 5,9 GB | `qwen-image-2.1` | 33 GB | 12 / 18 GB | Vulkan | uma figura de 768x512 em 2 min 40 s (8 núcleos Zen 4, CPU) |

**Modelos grandes, cujos especialistas transmitem do disco** (o disco determina a
velocidade: um NVMe rápido ajuda mais)

| Modelo | `--model` | Download | RAM | GPU | Medido |
|---|---|---|---|---|---|
| DeepSeek V4 Flash REAP 150B: 132 dos 256 especialistas | `deepseek-v4-flash-reap` | 85 GB | 16 / 32 GB | CUDA, Vulkan | |
| **DeepSeek V4 Flash** (284B): ferramentas | `deepseek-v4-flash` | 167 GB | 16 / 32 GB | CUDA, Vulkan | 0,93 tok/s com 32 GB (Ryzen 7 5800X), 1,24 com 63 GB (Ryzen 9 5950X), só CPU; 1,5-1,6 com CUDA (RTX 5080, 32 GB, dois NVMe) |
| **MiMo-V2.6 Flash** (309B): visão e ferramentas | `mimo-v2.6-flash` | 172 GB | 32 / 52 GB | CUDA, Vulkan | 2,34-3,37 tok/s (A, CPU) |
| **Qwen3.8-Flash-Next** (125B + 51B n-gram): visão e ferramentas | `qwen38-flash-next` | 186 GB | 24 / 32 GB | CUDA, Vulkan (integrada também) | 1,91-2,56 tok/s com 32-96 especialistas por camada; 3,99 com os especialistas int4 opcionais (A, CPU) |
| **Qwen3.8-Flash-Next** UD-IQ2_XS: especialistas de 2 bits e sua cabeça MTP (GGUF da unsloth) | `qwen38-flash-next-iq2xs` | 80 GB | 16 / 54 GB | CUDA, Vulkan (integrada também) | 55,8-56,6 tok/s com CUDA, 36,3-36,7 com Vulkan, metade na placa; 7,5-8,2 na CPU (D) |
| Qwen3.8-Flash-Next UD-IQ3_XXS: especialistas de 3 bits e sua cabeça MTP (GGUF da unsloth) | `qwen38-flash-next-iq3` | 88 GB | 16 / 62 GB | CUDA, Vulkan (integrada também) | 41,5-41,6 tok/s com CUDA, 33,0-33,4 com Vulkan, metade na placa (D) |
| **GLM-5.2** (744B): o modelo de referência, com o cabeçote MTP | `glm-5.2` | 429 GB | 16 / 24 GB | CUDA, Vulkan | 0,05-0,1 tok/s a frio num laptop de 25 GB; 1,83 num Ryzen AI Max+ 395 de 128 GB; 9,0-9,2 com 6x RTX 5090 |
| GLM-5.3 (744B): o mesmo motor, sem cabeçote MTP | `glm-5.3` | 419 GB | 16 / 24 GB | CUDA, Vulkan | |
| **Inkling** (975B): especialistas int4, pesos densos bf16 | `inkling` | 514 GB | 120 / 128 GB como baixado; 25 GB após uma [conversão para denso](docs/inkling.md) | CUDA, Vulkan | 0,25 tok/s (Ryzen 9 7900, 187 GB, RTX A6000) |
| MiMo-V2.6 Pro (1,02T): visão e ferramentas | `mimo-v2.6-pro` | 564 GB | 54 / 64 GB | CUDA, Vulkan | 0,66-0,79 tok/s (A, CPU) |
| **Kimi K3** (2,8T): o maior | `kimi-k3` | 1,56 TB | 32 / 64 GB | CUDA, Vulkan | cerca de 9,4 s por token, especialistas lidos a 6,3 GB/s |
| **Kimi K3.1 Pro** (2.8T): K3 com atenção esparsa além de 2048 tokens | `kimi-k3.1-pro` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | |

<a id="other-supported-models"></a>

**Manualmente: uma etapa de conversão ou preparação depois do download**

| Modelo | Download, depois em disco | RAM | GPU | Medido |
|---|---|---|---|---|
| **OLMoE** (7B): pequeno, para aprender as ferramentas | 14 GB, 7 GB após conversão para int8 | 8 GB | Vulkan | 22-23 tok/s (A, CPU) |
| **Ministral 3** (3B): denso, só texto, novo | 7.7 GB | 10 GB (estimativa) | CPU, Vulkan | não medido |
| Qwen3.8-27B (denso): texto e imagens | 56 GB, 51 GB após conversão | 20 GB em int4, 30 GB em int8 | Vulkan | 3,45 tok/s em int4, 2,1 em int8 (servidor de CPU com 16 threads) |
| **GLM-5.3-Flash** (321B): visão e ferramentas | 328 GB, convertido shard a shard para 195 GB | 25 GB | CUDA, Vulkan | cerca de 20 s por token a quente, 44 s a frio (6 núcleos, 25 GB, disco comum) |
| **DeepSeek V4.1 Flash** (552B): visão e ferramentas, sem conversão mas com uma preparação única | 510 GB | cerca de 18 GB mais o cache de especialistas (pico de 24,8 GB com 8 por camada) | Vulkan | 0,21-0,24 tok/s (servidor de CPU com 16 threads mantendo 68% dos especialistas) |
| **Hy4-Flash** | 220B-A12B | LatentMoE + Gated-MLA/DSA + SWA + iHC + Engram (hy4_flash, int4g64 / GGUF) |
| **Ergo** | 1.1T-A55B | GQA, sliding window + global NoPE layers, relu² MoE with per-expert norms (ergo, the MXFP4 release as it is / GGUF, CPU and CUDA) |
| **NemoChonk-Nano** | 95B-A7B | Gated DeltaProduct + DSA attention, latent MoE with a shortcut expert, MTP head, contexts to 1M (nemochonk, int4g64 / MXFP4 experts, CPU and CUDA) |
| **Qwen3-ASR** | 1.7B, 0.6B | speech to text: Whisper-style audio encoder + Qwen3 decoder, served at `POST /v1/audio/transcriptions` (qwen3_asr, BF16 safetensors / Q8_0 GGUF, CPU) |

<a id="from-a-gguf"></a>

**A partir de um GGUF: os arquivos publicados, lidos como são**

O `./coli import` recebe o primeiro arquivo de um GGUF (as outras partes ao lado) e
escreve um diretório de modelo ao lado dele; depois esse diretório vai em `--model`, como
qualquer outro ([gguf.md](docs/gguf.md)). Nada é convertido nem quantizado de novo: os blocos
rodam como o arquivo os guarda, de IQ1_S a Q8_0, F16, BF16 e MXFP4. Os motores de todos os
modelos de chat acima também leem GGUFs ([as arquiteturas](docs/gguf.md#supported-architectures));
estes modelos vêm como GGUF:

| Modelo | GGUF | GPU | Medido |
|---|---|---|---|
| **Mistral-Large-4** (1T, 52B ativos): texto, figuras, raciocínio e ferramentas | unsloth, UD-IQ1_S 233 GB | CUDA, Vulkan | 1,34-1,36 tok/s com CUDA, 1,16-1,17 com Vulkan (D) |
| **Muse Spark Open** (816B, 42B ativos): texto e ferramentas, sob o acordo de licença da Meta | unsloth, de UD-IQ1_S 176 GB a UD-Q4_K_XL 505 GB | CUDA, Vulkan | 1,55-1,58 tok/s com Vulkan, 1,34-1,40 com CUDA, 0,83-0,89 na CPU (D) |
| **Inkling-2-Small** (594B, 17B ativos): texto, figuras e ferramentas, Apache 2,0 ([inkling.md](docs/inkling.md#inkling-2-small)) | unsloth, de UD-IQ1_S 171,7 GB a UD-Q4_K_XL 354 GB, as figuras pelo seu mmproj; ou o nosso int4 g64 a partir do lançamento NVFP4 | CUDA, Vulkan | UD-IQ1_S: 2,80-2,87 tok/s com CUDA, 2,75-2,82 com Vulkan (D) |
| **Inkling-2-Mini** (26,4B, 3,4B ativos, as camadas do meio três vezes): texto, figuras e ferramentas, Apache 2,0 ([inkling.md](docs/inkling.md#inkling-2-mini)) | unsloth, de UD-IQ2_XXS 8,5 GB a UD-Q4_K_XL 17,6 GB, as figuras pelo seu mmproj; ou o nosso int4 g64 a partir do lançamento NVFP4 | CUDA, Vulkan | UD-Q4_K_XL: 39,2-39,4 tok/s com Vulkan, 40,9-41,1 com CUDA, 8,0-8,1 na CPU (D) |
| **Flint** (40B, 2.5B ativos): texto e ferramentas, Apache 2,0 | unsloth, de UD-IQ1_M 11,4 GB a BF16 79,6 GB | CUDA, Vulkan | UD-Q4_K_XL: 77,4 tok/s com CUDA, 77,7 com Vulkan, 15,8 na CPU (D) |
| **LFM3-VL-2B**: texto, figuras e ferramentas, LFM Open License | LiquidAI, de QAD-Q4_0 a BF16 (ou o checkpoint, convertido) | CUDA, Vulkan | Q4_K_M: 235,1 tok/s com CUDA, 214,1 com Vulkan, 34,5 na CPU (D) |
| **Qwen-Image-2.1** e o seu **Turbo**: texto para figura, licença não comercial ([qwen-image.md](docs/qwen-image.md#gguf-unsloth)) | unsloth, Q2_K 2.5 GB a F16 14.2 GB, com um GGUF Qwen3-VL-8B-Instruct como codificador de texto | Vulkan | Turbo Q4_K_M, 1024x1024 em 8 passos: 37 s de denoising com Vulkan (D); a 512x512, 8.4-9.3 s por passo na CPU (A) |

Os modelos maiores das tabelas acima a partir dos seus GGUFs, na mesma máquina: [Benchmarks](#large-models-on-the-same-machine).

**Modelos de decisão** (eles respondem a perguntas do
[System One](#system-one-a-decision-with-a-probability), não conversam)

| Modelo | Download, depois em disco | RAM | GPU | Medido |
|---|---|---|---|---|
| **Laya** (Convai Innovations), inglês | 0,85 GB | 1,7 GB | CPU, CUDA | 219 ms para uma pergunta, 882 ms para três (B); doze em 0,69 s com CUDA, 11,4-13,0 s na CPU (D) |
| **GLiNER2.5-Decide** (fastino), inglês | 1,95 GB | 1,9 GB | CPU, CUDA | 294 ms para uma pergunta, 897 ms para três (B, sob carga); doze em 0,16-0,21 s com CUDA, 2,0-2,6 s na CPU (D) |
| **Clef** (Cloudflare): Qwen3.8-27B com um cabeçote de decisão, também conversa | 55 GB, 52 GB após conversão | de 19 GB em int4 a 55 GB em f16 | CPU | 20,4 s por requisição em int8 (A) |

As máquinas:
**A** um desktop Ryzen 7 PRO 8700GE (8 núcleos, 61-64 GB DDR5, NVMe, Radeon 780M
integrada);
**B** um laptop i7-1355U;
**C** uma RTX 3070 de 8 GB numa máquina Threadripper 3945WX, com as camadas densas
e as camadas DeltaNet na placa (contêiner int4 por linha);
**D** um i5-13500 com 62 GB de RAM, uma RTX PRO 4000 Blackwell SFF (24 GB) e dois
NVMe num array md: a máquina das [tabelas de benchmark](#benchmarks).
Cada número vem da página do modelo em [docs/](docs/) ou de
[the benchmark tables](docs/benchmarks.md), com as configurações exatas.

Cada família tem a sua página: [qwen36.md](docs/qwen36.md) (Qwen3.6, Qwen3-Coder,
Qwen3.8-27B, Flint, Muse Spark Open, LFM3-VL), [mistral-large4.md](docs/mistral-large4.md), [gguf.md](docs/gguf.md), [qwen38.md](docs/qwen38.md), [deepseek-v4.md](docs/deepseek-v4.md),
[deepseek-v41.md](docs/deepseek-v41.md), [mimo.md](docs/mimo.md),
[glm53-flash.md](docs/glm53-flash.md), [inkling.md](docs/inkling.md),
[kimi_k3.md](docs/kimi_k3.md), [qwen-image.md](docs/qwen-image.md),
[laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md),
[clef.md](docs/clef.md), e o GLM-5.2 no
[Guia de Início Rápido](docs/quickstart.md#3-get-the-model).
Checkpoints com a mesma arquitetura de um modelo suportado, como o KAT-Coder v2.5
no motor Qwen3.6, rodam sem alteração.

## GPUs

### Não é preciso GPU

Todo motor roda na CPU sem nada mais instalado. A GPU é um lugar mais rápido para
guardar os pesos, não um requisito: nos modelos grandes o disco determina a
velocidade, nos pequenos, a RAM.

### Vulkan: qualquer GPU

Todo motor de MoE pode usar qualquer GPU com driver Vulkan 1.2 (AMD, Intel,
NVIDIA, integrada ou dedicada) de duas maneiras:

- **o tier de especialistas**: um cache dos especialistas roteados na memória da
  GPU, preenchido na inicialização com os especialistas que as suas conversas
  anteriores usaram e se adaptando enquanto você conversa. A GPU calcula os
  especialistas que ela mantém, enquanto a CPU calcula o resto;
- **a cadeia densa**: uma camada inteira registrada como uma única submissão à
  GPU, com o estado de execução do modelo mantido na GPU de uma camada para a
  seguinte.

Medido na Radeon 780M integrada da máquina A, com os arquivos do modelo removidos
do cache de páginas antes de cada execução, 100 tokens decodificados
([vulkan.md](docs/vulkan.md#the-chain-on-a-radeon-780m)):

| | CPU | Vulkan, tier de especialistas | Vulkan, tier e cadeia densa |
|---|---|---|---|
| Qwen3.6-35B-A3B, decodificação | 6,0 tok/s | 8,0 tok/s | **9,9 tok/s** |
| Qwen3.6-35B-A3B, um prompt de 512 tokens | 35,7 s | 12,2 s | **9,5 s** |
| Qwen3.8-Flash-Next (especialistas int4), decodificação | 3,5 tok/s | **3,8 tok/s** | 3,2 tok/s |
| Qwen3.8-Flash-Next, um prompt de 512 tokens | 43,6 s | 38,7 s | **30,1 s** |
| OLMoE, decodificação (a quente) | **23,1 tok/s** | 12,8 tok/s | 17,3 tok/s |

Uma GPU integrada compartilha a RAM da CPU. O que ela economiza é o trabalho e as
leituras de disco dos especialistas que ela mantém; por isso compensa num modelo
como o Qwen3.6, e um modelo pequeno cujos especialistas já estão na RAM, como o
OLMoE, pode perder. É por isso que a configuração liga o Vulkan numa GPU integrada
apenas para o Qwen3.6, o Qwen3-Coder e o Qwen3.8-Flash-Next, e por isso cada motor
decide sozinho se roda ali a cadeia densa (Qwen3.6 sim, Qwen3.8 não).
`--backend vulkan` pede Vulkan de qualquer maneira.

**Ligar ou desligar a GPU.** `coli setup --backend vulkan` usa a GPU para qualquer
modelo, e `coli setup --backend cpu` (ou `--no-gpu`) mantém tudo na CPU. Um motor
compilado com Vulkan só usa a GPU com `COLI_VULKAN=1` no ambiente de `coli chat`,
`serve` ou `web` (a configuração define isso quando escolheu Vulkan); sem ela, o
motor roda na CPU. Com a GPU ligada, `COLI_VK_CHAIN=0` mantém o tier de
especialistas e roda as camadas densas na CPU. Numa GPU integrada, experimente os
dois: num laptop com Intel Iris Xe (Core i7-1355U), o Qwen3.6 decodificou 2,1 tok/s
na CPU, 1,7 a 1,9 com Vulkan, e 2,1 com a cadeia densa desligada.

Numa GPU dedicada o setup compila Vulkan para todo motor (CUDA primeiro, onde o
motor tem e o toolkit está instalado), com as camadas densas na placa. É o caso
para o qual o projeto foi pensado. Numa RTX PRO 4000 (24 GB, máquina D) o
Qwen3.6-35B-A3B decodifica a 92,9 tok/s e lê um prompt a 2076, o OLMoE a 299,4 e
6867 ([a tabela](#three-backends-on-one-machine)). Um modelo maior que a placa
guarda os especialistas que a placa não comporta num pool na RAM, e a cada passo
a CPU calcula esses enquanto a placa calcula os seus, no mesmo frame: o
Qwen3.8-Flash-Next IQ2_XS (68 GB) decodifica a 50,6 tok/s
([vulkan.md](docs/vulkan.md#the-routed-experts-in-the-frame-vk_dmoeh)). Um
usuário mediu o Qwen3.6 a 17-19 tok/s numa Tesla V100 16 GB
([#1852](https://github.com/JustVugg/colibri/issues/1852)). Números da sua placa
são bem-vindos.

**Placas sem Resizable BAR** agora funcionam. Uma placa assim (toda placa Turing,
placas Ampere no firmware de lançamento, placas AMD mais antigas com a opção
desligada) deixa a CPU escrever diretamente apenas cerca de 256 MB da sua memória;
o colibri agora copia os pesos por um buffer intermediário, por conta própria. O
caminho é testado forçando-o e emulando a janela pequena em três dispositivos, e
não custa nada mensurável na 780M; não foi medido numa placa sem Resizable BAR
([vulkan.md](docs/vulkan.md#memory-placement-without-resizable-bar)).

A CI verifica o caminho Vulkan de cada motor contra os tokens da CPU, num driver
de software. A GPU soma os números em outra ordem e mantém algumas ativações em
f32 onde a CPU as arredonda, então uma resposta longa pode divergir da CPU numa
palavra ([vulkan.md](docs/vulkan.md#the-other-engines)).

### CUDA: placas NVIDIA

O setup compila CUDA no Linux quando o CUDA toolkit está instalado, para os
motores que têm um caminho CUDA: GLM-5.2/5.3 e Mistral-Large-4, GLM-5.3-Flash,
Inkling, Kimi K3, DeepSeek V4 Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
Qwen3.8-Flash-Next, Qwen3.6 com os modelos que ele roda, o OLMoE e os motores
de decisão (Laya, GLiNER2.5-Decide). No Windows o motor CUDA é uma DLL
separada ([windows.md](docs/windows.md)), e toda release a traz compilada:
`colibri-<versão>-windows-x86_64-cuda.zip` tem a `coli_cuda.dll` (placas de
compute capability 7.5 ou mais nova) e os motores colibri, glm53, qwen36, qwen38,
kimi_k3, deepseek_v41, mimo, inkling, olmoe, laya e gliner_decide que a carregam, com as DLLs CUDA do DeepSeek V4. Descompacte por cima
do arquivo principal e o setup escolhe CUDA.

- **Todas as camadas na placa** para Qwen3.6, Qwen3.8 e OLMoE: as camadas
  densas, a atenção e os especialistas que a placa guarda rodam como uma só
  cadeia, e os que ela não guarda rodam na CPU. Numa RTX PRO 4000 o
  Qwen3.6-35B-A3B UD-Q4_K_M decodifica a 104,8 tok/s e lê um prompt a 3491, o
  OLMoE a 354,6 e 10418 ([a tabela](#three-backends-on-one-machine)).
- **DeepSeek V4 Flash, MiMo-V2.6 e Qwen-Image também na cadeia**, com o host calculando
  só os especialistas que a placa não guarda. Na mesma placa, o DeepSeek V4 Flash
  UD-IQ1_S lê um prompt de 1000 tokens a 54,6-59,2 tok/s depois da primeira resposta e
  decodifica a quarta a 11,1-11,3 (27,4-28,0 e 7,0 sem a cadeia); o MiMo-V2.6-Flash
  Q2_K_S lê um prompt de 2832 tokens em 86,9 s em vez de 296,5; o Qwen-Image-2.1 Turbo
  desenha 1024x1024 em 8 passos em 23,7 s, contra 46,6 com Vulkan
  ([cuda.md](docs/cuda.md)).
- **Um tier de especialistas na placa para todo motor** (`cu_tier.h`), e as
  matrizes densas nela para DeepSeek V4, V4.1, Kimi K3, GLM-5.3 e MiMo
  (`cu_dense.h`).
- **Os blocos de um GGUF na placa** (`cuda_bd.cuh`): todo tipo de bloco ggml de
  32 pesos ou mais, cada linha como o arquivo a guarda; um prompt passa pelos
  tensor cores ([gguf.md](docs/gguf.md)).
- **O tier de especialistas em VRAM** mantém na placa os especialistas mais
  quentes, escolhidos a partir do roteamento medido; os que faltam calculam na CPU
  ao mesmo tempo. O Qwen3.6 em duas placas de 8 GB (RTX 3070 e Quadro RTX 4000)
  decodificou 11,3 tok/s com histórico a quente
  ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md)); o GLM-5.2 em seis RTX 5090 com
  todos os especialistas residentes, 9,0-9,2 tok/s
  ([benchmarks.md](docs/benchmarks.md)); o DeepSeek V4 Flash numa RTX 5080, 1,5-1,6
  tok/s e um prompt de 3.324 tokens em 90 s
  ([deepseek-v4.md](docs/deepseek-v4.md)).
- **As camadas DeltaNet do Qwen3.6 na placa** (`Q36_DN_GPU=1`,
  opcional). Cada uma das 30 camadas DeltaNet do Qwen3.6 copiava seus dados entre
  a placa e a CPU quatro vezes por token; agora um token de decodificação roda a
  camada inteira na placa, com o estado recorrente guardado na VRAM. Numa RTX 3070
  com as camadas densas na VRAM: 25,4 a 30,0 tok/s
  ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md#the-deltanet-layer-on-the-card-q36_dn_gpu1)).
- **Placas mais antigas.** Se o kit CUDA não compila mais para a sua placa (CUDA
  13 e uma V100, em [#1852](https://github.com/JustVugg/colibri/issues/1852)), a
  configuração percebe isso antes de compilar e usa a placa via Vulkan, dizendo o
  motivo; um kit CUDA 12.x traz o caminho CUDA de volta. O tier CUDA do DeepSeek V4
  também compila para Pascal e Turing
  (`CUDA_ARCH=portable-pre-ampere NO_TC=1`).

Tudo isso: [docs/cuda.md](docs/cuda.md).

### Apple Silicon

Um backend Metal faz a matemática dos especialistas na GPU de memória unificada
para vários motores ([docs/metal.md](docs/metal.md)). O arquivo macOS da versão
traz `colibri`, `inkling` e `kimi_k3` compilados com ele: `COLI_METAL=1`
(`K3_METAL=1` para o Kimi K3) o liga, e sem isso eles rodam na CPU. A partir do
código, compile com `METAL=1`; a configuração de um passo compila para a CPU.

<a id="system-one-mode-ask-a-closed-question"></a>

<a id="system-one-a-decision-with-a-probability"></a>

## System One: uma decisão com uma probabilidade

A maior parte do que as pessoas pedem a um modelo é uma escolha, não um parágrafo:
qual fila, qual veredito, sim ou não. O `POST /v1/systemone` recebe um estado
(texto ou JSON) e perguntas tipadas, e responde cada uma com a probabilidade de
cada opção permitida e uma confiança. Nada é gerado, então nenhuma resposta pode
cair fora da sua lista, e "o modelo não tem certeza" é um número no qual você pode
aplicar um limiar.

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "340 lines, 8 files, no tests. CI is green but nothing covers that path.",
  "questions": {
    "review": {"type": "choice", "instructions": "What should the reviewer do?",
               "criteria": {"merge": null, "request changes": null, "close": null}},
    "risky":  {"type": "noul", "instructions": "Is this change risky?"}}}'
```

Um `choice` volta com o rótulo escolhido, uma probabilidade para cada rótulo e uma
`confidence` de 0 (plana) a 1 (certa); um `noul` com a probabilidade de sim; um
`score` com o nível esperado.

Quem responde:

- **Qualquer modelo de chat que o colibri roda**, por pontuação: ele lê a
  probabilidade de cada opção em vez de escrever uma resposta. Muitas perguntas
  sobre um documento leem o documento uma vez só: no Qwen3.6, quatro perguntas
  sobre um documento voltaram 5,7× mais rápido do que gerar as mesmas respostas na
  mesma máquina com CPU.
- **Três modelos de decisão**, nativamente, numa única passada direta com a
  calibração que os autores ajustaram: [Laya](docs/laya.md) (Convai Innovations),
  [GLiNER2.5-Decide](docs/gliner_decide.md) (fastino) e [Clef](docs/clef.md)
  (Cloudflare; também conversa). Os tamanhos e as velocidades estão na
  [tabela dos modelos de decisão](#which-model-for-my-machine).

**Migrar do Jev.** A requisição e a resposta são as da API Jev da TypeSafe, então
um cliente Jev migra para o colibri mudando só a URL base e nada mais:
`TYPESAFE_BASE_URL=http://127.0.0.1:8000` (a chave que ele já envia é aceita por um
servidor iniciado sem `COLI_API_KEY`). Os dois SDKs oficiais, sem modificação, são
testados contra o `coli serve`.

O mesmo modo está no terminal (`/decide merge | request changes | close` no
`coli chat`) e na página System One do chat. A requisição e a resposta por
inteiro, as regras de pontuação e onde isso não ajuda:
[docs/systemone.md](docs/systemone.md).

## O chat no navegador

O `coli web` inicia o modelo e o chat na frente dele, e abre o chat no navegador; a
configuração de um passo também. O `coli ui` abre o mesmo chat ao lado de um `coli serve` que
já está em execução, nesta máquina ou em outra. O raciocínio no seu próprio bloco, as fórmulas
que um modelo escreve em LaTeX desenhadas como matemática, imagens para os modelos com torre de
visão (e a edição de uma imagem com o Qwen-Image), documentos (PDF, Word, OpenDocument,
PowerPoint, páginas web, texto) lidos na mensagem, busca na web, o mapa de especialistas, um
monitor ao vivo, o System One, a página de Modelos e os agentes de programação já apontados
para o colibri. Sete idiomas, tema claro e escuro. Veja [ui/README.md](ui/README.md).

<p align="center">
  <img src="docs/media/ui/ui-chat.png" width="900" alt="o novo chat: uma pergunta, o raciocínio recolhido, a resposta e a sua velocidade">
</p>
<p align="center"><em>LFM3-VL-2B na CPU de um i5-13500, 32 tok/s.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-monitor.png" width="900" alt="o monitor: o estado do modelo, a velocidade, os tokens escritos, o prompt, a CPU e a RAM do motor">
</p>
<p align="center"><em>O <strong>monitor</strong> enquanto o LFM3-VL-2B escreve: 31,6 tok/s, o prompt lido em 0,1 s, 2,1 GB de RAM.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-experts.png" width="900" alt="o chat com o mapa de especialistas aberto: uma célula por especialista em cada um dos 16 blocos do OLMoE">
</p>
<p align="center"><em>O OLMoE com o <strong>mapa de especialistas</strong> aberto ao lado do chat: uma célula por especialista em cada bloco, branca quando
escolhido neste passo, âmbar quando usado nesta resposta.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-systemone.png" width="900" alt="a página System One: um pull request lido uma vez, uma probabilidade para cada resposta permitida, e o quanto o modelo tem certeza">
</p>
<p align="center"><em><strong>System One</strong>: dê ao modelo um documento e as únicas respostas que ele pode escolher. Aqui o Qwen3.6-35B numa RTX PRO 4000
lê um pull request que quebra o limite de tamanho de um cache: <strong>request changes a 81%</strong>, entropia 0,56 (incerto), 98 tokens lidos, 0 gerados.</em></p>

O **profiling** do monitor mostra onde cada turno gastou o seu tempo, fase por fase (a espera
pelos especialistas, as suas matmuls, a atenção, a LM head), turno após turno.

### A interface no terminal

O `coli tui` é o mesmo chat num terminal, um único arquivo C sem bibliotecas: as
conversas, a resposta em streaming com o raciocínio recolhido, o monitor (`F2`) com
a CPU e a RAM do motor, a GPU e a sua VRAM e o perfil de cada turno, o mapa de
especialistas (`ctrl+e`) e o colibri da página de chat, desenhado como imagem onde
o terminal desenha sixel (Windows Terminal, foot, WezTerm). Ele se conecta a um
`coli serve` em execução, ou inicia um com `--model`. Veja [docs/tui.md](docs/tui.md).
`coli chat` continua sendo o chat clássico, uma linha por vez, que um script ou um pipe também pode usar.

<p align="center">
  <img src="docs/media/tui/tui-chat.png" width="900" alt="a interface no terminal: as conversas, uma pergunta, o raciocínio recolhido, a resposta, a sua velocidade e o colibri sobre a caixa de texto">
</p>
<p align="center"><em>Qwen3.8-Flash-Next numa RTX PRO 4000 através do <code>coli serve</code>, com um contexto de 64K.</em></p>

## Use-o a partir de outras aplicações

O `coli serve` (que a configuração inicia para você) é um servidor com várias APIs:

- **Compatível com OpenAI**: `/v1/chat/completions`, `/v1/completions` e
  `/v1/models`, com streaming, respostas em JSON, sequências de parada e logprobs;
- **Compatível com Anthropic**: `/v1/messages`, de modo que o Claude Code e os SDKs
  da Anthropic funcionam contra ele;
- **tool calling** em todo motor de chat exceto Inkling e OLMoE, cada um no
  formato nativo do seu modelo ([the per-engine table](docs/api.md#tool-calling-support));
- **imagens de entrada** no GLM-5.3-Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
  Qwen3.8-Flash-Next, Qwen3.8-27B, LFM3-VL e Mistral-Large-4 (de um GGUF, com o
  arquivo `mmproj` ao lado): um caminho numa mensagem do `coli chat`, um anexo no
  `coli web` ou no `coli ui`, ou uma parte `image_url`;
- **documentos de entrada** em todo motor de chat: `/file PATH` no `coli chat` (ou
  `coli chat --file PATH`) envia o texto de um arquivo de texto ou de um PDF com a
  próxima mensagem. Só é lido um arquivo nomeado assim, nunca um caminho dentro de uma
  mensagem; ele precisa ser um arquivo regular com sufixo de texto ou `.pdf`, de até
  64 MiB e 2 milhões de caracteres. Um PDF é analisado num processo separado, com limite
  de tempo e de memória, por `pdftotext` (poppler) ou `pypdf`;
- **figuras de saída** com o Qwen-Image-2.1 em `POST /v1/images/generations` e editadas em `POST /v1/images/edits`,
  e desenhadas dentro do terminal pelo `coli chat`
  ([qwen-image.md](docs/qwen-image.md));
- **decisões** em `POST /v1/systemone` ([acima](#system-one-a-decision-with-a-probability));
- **várias conversas ao mesmo tempo** em todo motor de texto: `coli serve
  --kv-slots N` mantém até 16, cada uma com o seu próprio cache, e decodifica os
  próximos tokens delas juntos ([api.md](docs/api.md#isolated-kv-contexts)).

CLIs de código e editores se conectam como a qualquer provedor compatível com
OpenAI: URL base `http://127.0.0.1:8000/v1`, o id do modelo que `coli status`
imprime, qualquer chave não vazia
([docs/api.md](docs/api.md#connect-a-coding-cli-or-editor)).

<a id="how-it-works"></a>

## Como funciona

<p align="center">
  <img src="docs/media/token-path.png" width="880" alt="roteia, une, posiciona, sobrepõe, aprende">
</p>

Cada camada de cada token percorre os mesmos cinco passos: rotear, unir,
posicionar, sobrepor, aprender. O objetivo do projeto é que **o posicionamento
decida apenas a velocidade**: as decisões do roteador e a precisão dos pesos são
as mesmas se um especialista respondeu da VRAM, da RAM ou do disco.

<p align="center">
  <img src="docs/media/tiers.png" width="880" alt="VRAM, RAM e NVMe como três tiers de residência de especialistas">
</p>

- **Um JIT para os pesos.** Um compilador JIT nunca compila o programa inteiro:
  ele observa o que roda e compila os caminhos quentes. O colibri faz a mesma
  aposta com os pesos. O calor de roteamento medido decide quais especialistas
  ganham VRAM, RAM ou disco: um cache LRU por camada, mais um conjunto fixado de
  especialistas quentes aprendido das suas próprias conversas (`.coli_usage`,
  atualizado a cada turno). O colibri fica mais rápido quanto mais você o usa.
  Funciona porque o roteamento tem estrutura mensurável (o
  [atlas de especialistas](https://github.com/JustVugg/colibri/issues/175)).
- **Nunca esperar pelo disco duas vezes.** As três matrizes de um especialista são
  lidas num único `pread`; um pool de carregadores lê os especialistas que faltam
  enquanto os residentes calculam; um lote de posições lê cada especialista uma
  vez; uma thread de lookahead do roteador pode pré-buscar a próxima camada (o
  roteamento do GLM-5.2 é 71,6% previsível uma camada à frente). `DIRECT=1`
  (O_DIRECT) costuma render muito em NVMe rápido e é neutro ou pior nos outros:
  meça no seu ([tuning.md](docs/tuning.md)).
- **Mais de um SSD.** `COLI_MODEL_MIRROR=/second/glm52_i4 ./coli chat --model /fast/glm52_i4`
  lê de uma cópia num segundo disco. Dois NVMe em controladores independentes
  mediram +37,5% na decodificação; um espelho parcial num disco menor também
  funciona ([multidisk.md](docs/multidisk.md)).
- **De um laptop a um rack.** Num laptop de 25 GB, todo especialista é transmitido
  do disco, lentamente e corretamente; num host grande, todo especialista fica
  residente (`CUDA_EXPERT_GB=auto PIN_GB=all`) e o disco sai da conta da
  decodificação. `COLI_NUMA=1` espalha os pesos residentes pelos controladores de
  memória de um host com vários sockets, e um modo de cluster local roda
  especialistas roteados em outras máquinas ([cluster.md](docs/cluster.md)).
- **Um modelo fiel.** Todo motor é verificado na CI contra a implementação de
  referência do seu modelo, num fixture pequeno. A atenção MLA do GLM-5.2 mantém
  um estado KV comprimido (576 floats por token em vez de 32.768, 57× menor) que
  sobrevive a reinicializações, então uma conversa reabre sem prompt para ler de
  novo.
- **Especulação que se paga.** O cabeçote MTP int8 do GLM-5.2 rascunha 2,2-2,8
  tokens por forward quando compensa; o cabeçote MTP do Qwen3.8-Flash-Next, ligado
  por padrão, acrescenta 16-20% com a mesma saída, e o prompt lookup, 6-7% em
  edições de código. O cabeçote do Qwen3.6 (`Q36_MTP=1`) leva o decode de
  99,7-104,5 a 115,8-120,1 tok/s com CUDA e de 83,2-83,8 a 99,9-109,3 com Vulkan
  (uma RTX PRO 4000). O cabeçote DSpark do DeepSeek V4.1 rascunha tão fundo
  quanto a sua confiança diz, e uma verificação pula os rascunhos que não podem
  compensar. Onde rascunhar custa mais do que economiza (DeepSeek V4), ele fica
  desligado ([speculative.md](docs/speculative.md),
  [tuning.md](docs/tuning.md#speculation-and-reproducibility)).

O motor é um arquivo C por família de modelos (`c/colibri.c` para o GLM-5.2) sobre
cabeçalhos compartilhados, sem BLAS e sem Python em tempo de execução: o Python
roda apenas a configuração, o launcher, os conversores e o gateway da API.

<a id="what-it-achieves"></a>

## Benchmarks

<p align="center">
  <img src="docs/media/ladder.png" width="880" alt="velocidade de decodificação medida do GLM-5.2 por classe de hardware">
</p>

O mesmo motor e o mesmo contêiner int4: o hardware só muda onde os especialistas
vivem. Decodificação do GLM-5.2, a partir de
[the full tables](docs/benchmarks.md):

- **6x RTX 5090, todos os especialistas residentes:** 5,8-6,8 tok/s, 9,0-9,2 com
  intercalação NUMA seletiva
  ([registro do experimento](docs/experiments/glm52-6x5090-2026-07-12.md));
- **128 GB, só CPU** (Ryzen AI Max+ 395): 1,83 tok/s a quente
  ([#200](https://github.com/JustVugg/colibri/issues/200));
- **uma única máquina classe laptop com RTX 5070 Ti:** 1,07 tok/s
  ([#273](https://github.com/JustVugg/colibri/issues/273));
- **o laptop de 25 GB onde isto começou:** 0,05-0,1 tok/s a frio, o piso honesto.

<a id="three-backends-on-one-machine"></a>

### Três backends numa máquina

Um i5-13500 com 62 GB de RAM e uma RTX PRO 4000 Blackwell SFF (24 GB, 70 W),
cada modelo servido pelo `coli serve`: um prompt novo de 450 tokens, depois uma
resposta de 128 tokens em streaming, o HTTP da requisição incluído; a melhor de
duas execuções, tok/s.

| GGUF | CUDA prompt | CUDA decode | Vulkan prompt | Vulkan decode | CPU prompt | CPU decode |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_M | 3491 | 104,8 | 2076 | 92,9 | 122,6 | 13,9 |
| LFM3-VL-2B Q4_K_M | 12317 | 235,1 | 8174 | 214,1 | 286,5 | 34,5 |
| OLMoE-1B-7B-0125-Instruct Q4_K_M | 10418 | 354,6 | 6867 | 299,4 | 279,9 | 47,4 |
| LFM3-VL-2B F16 | 11524 | 103,4 | 7767 | 99,3 | 49,7 | 6,4 |
| Qwen3.8-Flash-Next IQ2_XS (68 GB: os especialistas que a placa não comporta ficam na RAM) | 217,1 | 51,4 | 214,3 | 50,6 | 38,3 | 9,3 |

<a id="large-models-on-the-same-machine"></a>

### Modelos grandes na mesma máquina

A máquina D de novo, cada modelo a partir do seu GGUF publicado pelo `coli serve`:
o que nem a placa nem a RAM guardam vem dos dois NVMe. Tokens por segundo, da
página de cada modelo:

| GGUF | tamanho | backend | prompt | decode |
|---|---:|---|---:|---:|
| Inkling-Small UD-IQ2_XXS | 77 GB | Vulkan | 15,1-33,1 | 10,92-11,53 ([vulkan.md](docs/vulkan.md)) |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | CUDA | 478-492 | 41,5 † |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | Vulkan | 276 | 33,0-33,4 † |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | CUDA | 2832 tokens em 86,9 s | 5,4-8,7 ([cuda.md](docs/cuda.md#mimo-v26-on-cuda-every-layer-on-the-cuda-chain-mimo_cuchainh)) |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | Vulkan | 8,2 | 7,8 ([gguf.md](docs/gguf.md)) |
| DeepSeek V4 Flash 0731 UD-IQ2_XXS | 85 GB | Vulkan | 19,7-20,4 | 6,18-6,25 ([vulkan.md](docs/vulkan.md)) |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | CUDA | 54,6-59,2 | 9,4-11,3 ‡ |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | Vulkan | 21,1-21,3 | 6,6-7,1 ‡ |
| DeepSeek V4.1 Flash UD-IQ1_S |  | Vulkan | 31,8 sobre 3403 tokens | 5,01-5,29 ([deepseek-v41.md](docs/deepseek-v41.md)) |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | CUDA | 17,1-17,5 | 5,2 † |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | Vulkan | 20,9-23,4 | 5,2-6,0 ‡ |
| Muse Spark Open UD-IQ1_S | 176 GB | Vulkan | 5,0-5,3 | 1,55-1,58 ([qwen36.md](docs/qwen36.md#muse-spark-open)) |
| Mistral-Large-4 UD-IQ1_S | 233 GB | CUDA | 240 tokens em 66-82 s | 1,34-1,36 ([mistral-large4.md](docs/mistral-large4.md)) |
| GLM-5.2 UD-IQ1_S | 202 GB | Vulkan |  | 0,633-0,658 ([gguf.md](docs/gguf.md)) |
| Kimi K3 UD-IQ1_S | 594 GB | Vulkan | 31 tokens em 46,5 s | 0,349 ([gguf.md](docs/gguf.md)) |

† Medido para a 2.2.0 na máquina D: um prompt de 1000 tokens, depois 300 tokens de decode.
‡ Medido para a 2.3.0 na máquina D do mesmo jeito, quatro respostas por servidor: o prompt depois da primeira resposta, o decode das seguintes.

### Contextos longos e agentes

- **Um contexto de 256k na velocidade de 64k.** Qwen3.8-Flash-Next IQ2_XS na
  cadeia CUDA da máquina D, com um contexto de 262144 tokens: prompt de 15,6 a
  151 tok/s, decode de 9,6 a 42,9 (o plano da RAM a um segmento do prompt, K/V
  em float16 na placa; a 65536 lê a 208 e decodifica a 52,2, a 131072 a 190 e 51,9)
  ([qwen38.md](docs/qwen38.md)).
- **Os turnos de um agente leem só o que é novo.** Uma requisição curta entre dois
  turnos (um agente pedindo o título da conversa) estaciona a conversa em vez de
  tomar o seu estado, em todo motor (`COLI_PARK`). O segundo turno do Hermes
  Agent no Qwen3.8-Flash-Next, 14810 tokens: de 86 s a 4,9 s
  ([qwen38.md](docs/qwen38.md#an-agents-turns)).
- **Caches KV em float16**: o GLM-5.3 a 131072 tokens ocupa 11,9 GB em vez de
  23,9 ([CHANGELOG](CHANGELOG.md)).

A qualidade é medida, não presumida: o custo do contêiner int4 e as ablações de
quantização estão em
[benchmarks.md](docs/benchmarks.md#quality-benchmark). Para acrescentar a sua
máquina, siga [the benchmark protocol](docs/benchmarking.md) e abra uma issue com
os números.

<a id="install-by-hand"></a>

## Instalar manualmente

<a id="1-get-colibri"></a>

**1. O programa.** Pegue o arquivo da sua plataforma em
[Releases](https://github.com/JustVugg/colibri/releases) (Linux x86_64 e aarch64, macOS,
Windows; não é preciso compilador, apenas [Python 3](https://www.python.org/downloads/)
para o launcher e a API) e descompacte, depois `python3 coli info`. Os motores de
Linux e Windows já vêm com Vulkan embutido, com os seus `shaders/` ao lado, e os
de macOS com Metal; para uma placa NVIDIA no Windows, acrescente o arquivo CUDA.
O arquivo aarch64 (um Raspberry Pi 4 ou 5, Graviton, Ampere) é armv8-a simples e roda na
CPU: um núcleo com as instruções dot-product é mais rápido com um motor compilado nele
([quickstart](docs/quickstart.md)). Ou compile a partir do código com `gcc` (ou clang) e
OpenMP; no FreeBSD x86-64, o `gmake` compila com o clang do sistema base e o seu OpenMP:

```bash
git clone https://github.com/JustVugg/colibri && cd colibri/c
./setup.sh                                # checks gcc/OpenMP, builds, self-tests
make qwen36 VK=1                          # one engine, here with Vulkan (CUDA=1 for CUDA)
```

<a id="2-get-the-model"></a>

**2. Um modelo.** Qualquer download de
[the tables above](#which-model-for-my-machine): os ids da configuração
correspondem a repositórios do Hugging Face, e a página de cada modelo tem o
comando de download e de conversão. Para o GLM-5.2 use o contêiner com escalas por
grupo (gs64) com o cabeçote MTP int8,
[`mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp`](https://huggingface.co/mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp)
(429 GB), ou [`Justvugg/GLM-5.3-colibri-int4-g64`](https://huggingface.co/Justvugg/GLM-5.3-colibri-int4-g64)
para o GLM-5.3 (419 GB, sem cabeçote MTP). Não use os espelhos int4 por linha mais
antigos: eles medem cerca de 9 pontos pior em qualidade e causaram as respostas em
laço da [#455](https://github.com/JustVugg/colibri/issues/455).
`./coli convert --model /nvme/glm52_i4` monta o mesmo contêiner a partir da versão
FP8, shard a shard, sem nunca precisar dos seus 756 GB no disco de uma vez. Como
conferir o cabeçote MTP e o resto:
[quickstart.md](docs/quickstart.md#3-get-the-model). Um GGUF que você já tem não precisa de conversão: `./coli import` no seu primeiro
arquivo ([acima](#from-a-gguf)).

<a id="3-run-it"></a>

**3. Rode.** A partir de `c/` num checkout do código, ou do arquivo da versão
descompactado. O launcher lê o `config.json` do modelo e escolhe o motor e o
template de chat dele, então os comandos são os mesmos para todo modelo:

```bash
./coli chat  --model /nvme/qwen36          # the classic chat in the terminal, a line at a time (scripts and pipes too)
./coli web   --model /nvme/qwen36          # API + the chat UI, opens a browser
./coli serve --model /nvme/qwen36          # the API alone
./coli plan  --model /nvme/qwen36          # where the model will live: VRAM, RAM, disk
./coli doctor --model /nvme/qwen36         # read-only check: is everything ready?
./coli tune  --model /nvme/qwen36          # measure and save this machine's fastest safe settings
./coli speedtest                           # speed test of the running model: a report to paste into an issue
./coli import /nvme/Flint-UD-Q4_K_XL.gguf  # a GGUF: writes Flint-UD-Q4_K_XL.colibri next to it
./coli ui                                  # the chat UI alone, next to a running coli serve
./coli tui                                 # the full-screen chat in the terminal, with the monitor and the expert map (on a running coli serve, or --model)
```

No Windows, o arquivo de uma versão traz `coli.cmd` (`coli.cmd chat --model
D:\qwen36`); a partir de um checkout do código, use `py -3 c\coli`. Os arquivos
`.exe` são os motores, não o launcher. Toda opção e variável:
[SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Pesquisa, e como ajudar

O colibri quer que modelos de fronteira dependam menos de hardware escasso e
custem menos para rodar. Isso significa mudar como os pesos são guardados e
movidos, decidir o que vive na VRAM, na RAM ou no armazenamento, sobrepor o
trabalho de CPU e GPU, e testar novas formas de decodificar. Nada é mantido por
ser convencional, e nada é adotado por um microbenchmark parecer rápido: o
resultado que decide é a inferência ponta a ponta em máquinas reais, com a
qualidade medida ao lado da velocidade. As questões em aberto:

| hipótese | evidência até agora | experimento ainda necessário |
|---|---|---|
| O histórico de roteamento posiciona especialistas melhor que um LRU simples | os pins aprendidos melhoram cargas de trabalho repetidas, mas podem sobreajustar a um prompt | A/Bs entre sessões, em dados reservados, cobrindo código, chat, multilíngue e contextos longos |
| Vários SSDs transformam largura de banda independente em velocidade de decodificação | dois NVMe independentes mediram +37,5% na decodificação; um terceiro disco mais lento foi neutro após striping ponderado ([measurements](docs/multidisk.md#what-has-been-measured)) | reproduzir em diferentes velocidades de disco, layouts de controlador e estados de cache |
| Um planejador ciente do hardware chega automaticamente perto da melhor configuração de cada máquina | os orçamentos de RAM/VRAM e vários backends são detectados hoje, e a configuração escolhe a compilação | comparar o plano gerado com uma varredura controlada de parâmetros em laptops, workstations, hosts NUMA e sistemas multi-GPU |
| Representações sem perda ou com qualidade limitada reduzem o movimento de pesos o bastante para importar | existem ablações de formato e quantização, com portões de correção e de qualidade | reproduzir qualidade, bytes movidos, latência e custo por token útil em conjunto, não só a taxa de compressão |
| Especulação ciente do roteamento compensa antes da residência quase total | os rascunhos por MTP e por gramática funcionam, mas o MTP também mediu 32% de perda perto de 85% de acerto de especialistas | mapear a superfície de equilíbrio entre aceitação, taxa de acerto de especialistas, união do lote e profundidade do rascunho |
| A sobreposição CPU/GPU esconde transferência e sincronização em vez de apenas mover o gargalo | há ganhos com CUDA, Metal e Vulkan, mas CPUs rápidas, GPUs integradas e baixa residência podem anulá-los | perfis por etapa e A/Bs de uma variável em PCIe, memória unificada e máquinas totalmente residentes, e mais placas dedicadas, para o tier e a cadeia Vulkan, do que a medida (uma RTX PRO 4000) |

Quer ajudar? Escolha uma linha e publique também os resultados negativos.
Registre o hardware, o commit, o modelo, o comando exato, o prompt, o estado do
cache, a vazão, o tempo até o primeiro token, a taxa de acerto de especialistas, os
bytes lidos e uma verificação de qualidade; mude uma variável, repita, e anexe os
logs brutos. Comece por [CONTRIBUTING.md](CONTRIBUTING.md) e
[the benchmark protocol](docs/benchmarking.md), depois
[abra uma issue](https://github.com/JustVugg/colibri/issues/new). Uma falha bem
controlada vale mais aqui do que um número rápido sem explicação.

## Documentação

| tópico | doc |
|---|---|
| A configuração de um passo e a instalação manual, em todas as plataformas | [quickstart.md](docs/quickstart.md) |
| Configurar por um assistente de IA, e o servidor MCP | [AI_SETUP.md](docs/AI_SETUP.md), [MCP_SERVER.md](docs/MCP_SERVER.md) |
| A API: OpenAI, Anthropic, ferramentas, slots de KV | [api.md](docs/api.md) |
| O System One e os modelos de decisão | [systemone.md](docs/systemone.md), [laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md), [clef.md](docs/clef.md) |
| Arquivos GGUF: as arquiteturas, os dois modos, o que cada motor faz com os blocos | [gguf.md](docs/gguf.md) |
| Os modelos no motor Qwen3.6 (Flint, Muse Spark Open, LFM3-VL) e o Mistral-Large-4 | [qwen36.md](docs/qwen36.md), [mistral-large4.md](docs/mistral-large4.md) |
| A interface de chat (`coli ui`) | [ui/README.md](ui/README.md) |
| A interface no terminal (`coli tui`) | [tui.md](docs/tui.md) |
| Vulkan: o tier de especialistas, a cadeia densa, placas sem Resizable BAR | [vulkan.md](docs/vulkan.md) |
| CUDA, e o tier CUDA do Qwen3.6 | [cuda.md](docs/cuda.md), [qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md) |
| Apple Silicon, Windows | [metal.md](docs/metal.md), [windows.md](docs/windows.md) |
| Ajuste, o cache que aprende, prefetch | [tuning.md](docs/tuning.md) |
| Decodificação especulativa: os cabeçotes MTP, o prompt lookup, a verificação | [speculative.md](docs/speculative.md) |
| Vários SSDs, várias máquinas | [multidisk.md](docs/multidisk.md), [cluster.md](docs/cluster.md) |
| Benchmarks e como medir | [benchmarks.md](docs/benchmarks.md), [benchmarking.md](docs/benchmarking.md) |
| Toda opção e variável de ambiente | [SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Rascunhos forçados por gramática, e os ABIs experimentais de embeddings | [grammar-draft.md](docs/grammar-draft.md), [segment-runtime.md](docs/segment-runtime.md), [edge-runtime.md](docs/edge-runtime.md) |

## Estrutura do repositório

```
start-here.sh, START-HERE.bat   the one-step setup (Linux and macOS, Windows)
Makefile                        root build/check entry point
c/
├── colibri.c             GLM-5.2/5.3, Mistral-Large-4  (make glm)
├── glm53.c               GLM-5.3-Flash  (make glm53)
├── inkling.c             Inkling  (make inkling)
├── kimi_k3.c             Kimi K3  (make kimi_k3)
├── deepseek_v4.c         DeepSeek V4 Flash  (make deepseek-v4)
├── deepseek_v41.c        DeepSeek V4.1 Flash  (make deepseek_v41)
├── mimo.c                MiMo-V2.6 Flash and Pro  (make mimo)
├── qwen38.c              Qwen3.8-Flash-Next  (make qwen38)
├── qwen36.c              Qwen3.6, Qwen3-Coder, Qwen3.8-27B, Flint, Muse Spark,
│                         LFM3-VL, Clef  (make qwen36)
├── olmoe.c               OLMoE  (make olmoe)
├── qwenimage.c           Qwen-Image-2.1  (make qwenimage)
├── laya.c                Laya  (make laya)
├── gliner_decide.c       GLiNER2.5-Decide  (make gliner_decide)
├── tui.c                 the terminal UI, a client of coli serve  (make colibri-tui)
│
├── st.h, quant.h, idot.h        safetensors reads, container decoders, integer kernels
├── expert_ffn.h, expert_store.h routed-expert kernel and streaming expert cache
├── tok.h, json.h, compat.h      tokenizer, JSON, Windows/macOS shims
├── route_trace.h, kv_prefix.h   routing telemetry (.coli_usage), KV prefix reuse
├── gguf.h, park.h               GGUF reader, a conversation parked between an agent's turns
├── decide_serve.h               the decision engines' side of System One
│
├── backend_cuda.*, cu_tier.h, cuda_chain.cu   optional CUDA tier and chains (CUDA=1)
├── backend_metal.*       optional Metal tier  (METAL=1)
├── backend_vulkan.*, vk_tier.c, vk_chain.c   optional Vulkan tier and dense chain (VK=1)
│
├── coli                  user-facing CLI
├── setup_*.py            the one-step setup: hardware, catalog, downloads, flow
├── mcp_server.py         the MCP server (coli mcp)
├── openai_server.py      OpenAI- and Anthropic-compatible HTTP gateway
├── resource_plan.py      RAM/VRAM planner behind coli plan and coli doctor
├── tools/                conversion, fixtures and benchmarks
└── tests/                dependency-free C and Python tests
ui/                       the chat UI (coli web, coli ui)
desktop/                  Tauri desktop shell around the chat UI
docker/                   container images
docs/                     reference docs, experiments, media
site/                     the website
```

**Um `.c` por família de modelos, sobre cabeçalhos únicos compartilhados.** Um
motor é dono da sua arquitetura e de nada mais; o que dois motores precisam junto
vive num cabeçalho que ambos incluem, então uma correção alcança todos de uma vez.
Da raiz do repositório, `make`, `make check` e `make clean` delegam ao Makefile do
motor.

## Apoiando o projeto

O colibri começou como um projeto de uma pessoa só, num laptop de 12 núcleos com
25 GB de RAM; hoje os seus números vêm de uma comunidade de máquinas reais. Se ele
lhe for útil:

- dê uma estrela no repositório e compartilhe-o;
- abra issues com números de benchmark do seu hardware: dados movem este projeto
  mais do que qualquer outra coisa;
- junte-se à [comunidade no Discord](https://discord.gg/RXV83nSZdk) para discutir
  experimentos, resultados de hardware e direções de pesquisa;
- fale com a gente pelas issues do GitHub para patrocinar o desenvolvimento ou
  doar hardware.

## Por que "colibrì"

O beija-flor pesa alguns gramas, fica pairando no mesmo lugar e visita mil flores
por dia. Este motor mantém vivo um gigante de 744 bilhões de parâmetros com ração
de beija-flor: 25 GB de RAM, doze núcleos de CPU e muita paciência de disco.

## Agradecimentos

O colibri é um motor; as mentes que ele roda são um presente. Obrigado às equipes
que liberam os seus pesos aberta e publicamente: **Z.ai** (GLM), **Moonshot AI**
(Kimi), **Alibaba Qwen**, **DeepSeek**, **Xiaomi** (MiMo), **Thinking Machines**
(Inkling), **Allen AI** (OLMoE), **Convai Innovations** (Laya), **fastino**
(GLiNER2.5-Decide) e **Cloudflare** (Clef); às pessoas que publicam contêineres
convertidos; e a todo colaborador que mediu, bissectou, replicou uma execução do
atlas ou enviou um patch. Código de terceiros neste repositório e as suas licenças:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Os experimentos de posicionamento, compressão e roteamento de especialistas do
projeto também se apoiam em ideias e evidências dos seguintes trabalhos abertos de
pesquisa e de sistemas:

- [REAP](https://github.com/CerebrasResearch/reap) e
  [EASY-EP](https://github.com/RUCAIBox/EASYEP) para importância de especialistas
  ciente da saída e específica por domínio.
- [SERE](https://github.com/JL-Cheng/SERE) para re-roteamento de especialistas por
  similaridade, e [ReMoE](https://github.com/BUAA-OSCAR/ReMoE) para ajuste fino do
  roteador ciente da localidade de cache.
- [MC-SMoE](https://github.com/UNITES-Lab/MC-SMoE) para fusão e compressão de
  especialistas guiada por roteamento.
- [MoBE](https://github.com/inclusionAI/MoBE) e
  [D²-MoE](https://github.com/lliai/D2MoE) para bases de especialistas
  compartilhadas e deltas de especialistas de posto baixo.
- [HybriMoE](https://github.com/PKU-SEC-Lab/HybriMoE) para escalonamento híbrido de
  especialistas entre CPU e GPU, [ScMoE](https://arxiv.org/abs/2404.05019) para
  sobrepor a comunicação dos especialistas à computação, e
  [OD-MoE](https://arxiv.org/abs/2512.03927) para carregamento distribuído de
  especialistas sob demanda.
- [vLLM](https://github.com/vllm-project/vllm),
  [llama.cpp](https://github.com/ggml-org/llama.cpp) e
  [kTransformers](https://github.com/kvcache-ai/ktransformers) pelos sistemas
  abertos de inferência e pelo trabalho de offload de especialistas que tornam as
  comparações reproduzíveis.

O motor também se apoia em trabalho de engenharia concreto, não só em ideias. Cada
um destes é usado ou reimplementado na árvore hoje:

- [safetensors](https://github.com/huggingface/safetensors): o contêiner que todo
  motor lê (`c/st.h`), incluindo os seus tipos fp8 e I64.
- [tiktoken](https://github.com/openai/tiktoken): o `c/tok.h` reimplementa o seu
  `byte_pair_encode` exatamente, unindo o par adjacente cuja concatenação tem o
  menor id de vocabulário, então um vocabulário derivado do tiktoken não precisa de
  lista de merges.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): o subconjunto de gramática
  GBNF em `c/grammar.h` segue a sintaxe dele e o seu PDA de conjunto de pilhas, e o
  caminho Metal toma emprestado o truque de residência `newBufferWithBytesNoCopy`.
- [vLLM](https://github.com/vllm-project/vllm): a referência para a semântica de
  saída que o motor reproduz posição a posição (por exemplo, onde a norma final cai
  em relação ao cabeçote LM).
- [transformers](https://github.com/huggingface/transformers): o oráculo: a CI
  reproduz um modelo de inicialização aleatória token a token contra ele.
- [DietGPU](https://github.com/facebookresearch/dietgpu): o codec ANS de GPU por
  trás do tier experimental de especialistas comprimidos (`COLI_ANS`).
- [rocWMMA](https://github.com/ROCm/rocWMMA): o backend HIP mapeia a API de
  fragmento/mma_sync `nvcuda::wmma` do CUDA para ele
  (`c/backend_gpu_compat.h`), e é isso que permite que um único fonte .cu compile
  para os dois fabricantes.

## Licença

Apache 2.0, Copyright 2026 Vincenzo Fornaro. Veja [LICENSE](LICENSE) e
[NOTICE](NOTICE). Cada modelo mantém a licença que os seus autores lhe deram (os
pesos do GLM-5.2 são publicados pela Z.ai sob MIT; o Qwen-Image-2.1 é apenas para
uso não comercial).
