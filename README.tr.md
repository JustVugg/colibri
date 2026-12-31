<p align="center">
  <img src="assets/colibri-logo.svg" width="480" alt="colibrì: minik motor, devasa model">
</p>

<h3 align="center">Çok büyük yapay zeka modelleri, zaten sahip olduğunuz bilgisayarda.</h3>
<p align="center">Sohbet, kod ve görseller, kendi makinenizde. Ücretsiz ve açık kaynak, hesap yok.</p>

<p align="center">
  <a href="#kurulum"><b>Kurulum</b></a> · <a href="#modeller">Modeller</a> · <a href="#donanım">Donanım</a> ·
  <a href="#uygulamalar">Uygulamalar</a> · <a href="#yardım">Yardım</a> · <a href="#colibri-desteği">Destek</a>
</p>

<p align="center">
  <a href="https://github.com/JustVugg/colibri/releases/latest"><img src="https://img.shields.io/github/v/release/JustVugg/colibri?label=download&color=2ea043" alt="colibri'yi indir"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/JustVugg/colibri" alt="Apache 2.0 lisansı"></a>
  <a href="https://justvugg.github.io/colibri"><img src="https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb" alt="Web sitesi"></a>
  <a href="https://discord.gg/RXV83nSZdk"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=fff" alt="Discord"></a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <a href="README.fa.md">Persian</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a> · <b>Türkçe</b></sub></p>

Yüz milyarlarca parametreli bir mixture-of-experts modeli, her sözcük için kendisinin yalnızca küçük bir bölümünü kullanır. colibri
bu bölümü RAM'de veya grafik kartında tutar ve model istediğinde geri kalanını diskten okur; böylece
belleğinizden çok daha büyük modeller sıradan bir bilgisayarda çalışır. Hiçbir şey makinenizden çıkmaz.

<a id="get-started"></a>

## Kurulum

### Masaüstü uygulaması

**[Windows, Linux veya Mac için colibri'yi indirin →](https://github.com/JustVugg/colibri/releases/latest)**

Uygulamayı kurun, bir model seçin ve sohbete başlayın. İlk açılışta uygulama bilgisayarınız için motoru ve
modeli indirir, orada hangi arka ucun en hızlı olduğunu ölçer ve onu başlatır. Kurulum dosyaları henüz imzalı değil: Windows veya
macOS uyarırsa [uygulamanın kılavuzuna](desktop/README.md#the-installers) bakın.

<sub>Dosyalar: `colibri-<version>-windows-x86_64-setup.exe` · `colibri-<version>-macos-arm64.dmg` ·
`colibri-<version>-linux-x86_64.AppImage` · `colibri-<version>-linux-x86_64.deb` · `colibri-<version>-linux-aarch64.deb`</sub>

<p align="center">
  <img src="docs/media/desktop/desktop-chat.png" width="900" alt="colibri penceresi: bir soru, katlanmış akıl yürütme, yanıt ve hızı">
</p>

### Terminal

Terminali mi tercih ediyorsunuz? colibri'yi kurun, ardından **`colibri launch`** çalıştırın. Hiçbir şey derlenmez ve başka hiçbir şey kurulmaz:
colibri kendi Python'unu getirir, bilgisayarınız için motor ise gerektiğinde gelir.

**Linux / Mac**

```sh
curl -fsSL https://github.com/JustVugg/colibri/releases/latest/download/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://github.com/JustVugg/colibri/releases/latest/download/install.ps1 | iex
```

Windows'ta ardından yeni bir terminal açın. Sonra:

```sh
colibri launch
```

Hangi modeli, nereye koyacağınızı, bağlamı ve kimin kullanabileceğini sorar; ardından indirir ve sunar.
[Terminal kılavuzu](docs/install.md).

[Kaynak koddan](docs/guide.md#get-started-in-one-step) (`./start-here.sh`, `START-HERE.bat`) ·
[Elle derleyin](docs/guide.md#install-by-hand) · [Docker](docker/README.md)

## Modeller

Aşağıdaki her sürüm yayımlandığı haliyle çalışır: colibri, GGUF dosyalarının bloklarını olduğu gibi okur, 1 bitten BF16'ya kadar, ya da
kendi int4 biçimini. Uygulamada veya `colibri launch` ile birini seçin; bilgisayarınızın yeterince büyük olup olmadığını söyler. **N GB'den itibaren**
modeli başlatmak için gereken bellektir, RAM ve grafik kartı birlikte; daha fazla bellek onu hızlandırır. Belleğinizden
büyük bir model yine de çalışır: tutmadığı parçalar diskten okunur, bu yüzden hızlı bir SSD önemlidir.

**Normal bir bilgisayara sığar**

<details>
<summary><b>Qwen4-35B-A3B</b> · sohbet, görseller ve araçlar · 8 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_S, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 21-113 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_S, Q2_K_XL, Q3_K_XXS, IQ3_XXS, IQ3_S, Q3_K, Q3_K_XL, Q4_K_S | 13-21 GB ve n-gram tablosu (22 veya 41 GB) |
| **Daha hızlı yanıtlar** | MTP başlığı (dosyaların içinde), DFlash2 taslak üreticisi (RadixArk) |  |

[Kılavuz](docs/qwen38.md#qwen4-35b-a3b)

</details>

<details>
<summary><b>Qwen3.6-35B-A3B</b> · sohbet ve araçlar · 10 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_S, UD-Q3_K_M, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-IQ4_NL_XL, UD-Q4_K_S, MXFP4_MOE, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 10-69 GB |
| **Unsloth** MTP başlığıyla | aynı sürümler, daha hızlı yanıtlar için | 11-71 GB |
| **colibri** | int4, 64'lük gruplarda | 23 GB |

[Kılavuz](docs/qwen36.md)

</details>

<details>
<summary><b>Qwen3-Coder-30B-A3B</b> · kod ve araçlar · 7 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-TQ1_0, UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, Q2_K, Q2_K_L, UD-Q2_K_XL, UD-IQ3_XXS, Q3_K_S, UD-Q3_K_XL, Q3_K_M, IQ4_XS, IQ4_NL, Q4_0, Q4_K_S, UD-Q4_K_XL, Q4_K_M, Q4_1, Q5_K_S, Q5_K_M, UD-Q5_K_XL, Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 8-61 GB |
| **colibri** | int4 | 19 GB |

[Kılavuz](docs/qwen36.md#unsloths-ggufs-the-setups-qwen3-coder)

</details>

<details>
<summary><b>Inkling-2-Mini</b> · sohbet, görseller ve araçlar · 4 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL | 8-23 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S | 9-11 GB |
| **colibri** | int4, 64'lük gruplarda, NVFP4 sürümünden |  |

[Kılavuz](docs/inkling.md#inkling-2-mini)

</details>

<details>
<summary><b>Qwen3.8-27B</b> · yoğun bir model: sohbet ve araçlar · 10 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_S, Q4_0, UD-Q4_K_M, Q4_1, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_M, UD-Q6_K_L, UD-Q6_K_XL, UD-Q8_K_L, Q8_0, UD-Q8_K_XL, BF16 | 6-55 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, her biri MTP başlığıyla da | 8-12 GB |
| **Daha hızlı yanıtlar** | MTP başlığı, DFlash2 taslak üreticisi (z-lab) |  |
| **Ternary-Bonsai-2.5-27B** (Prism ML) | her ağırlığı -1, 0 veya +1 olan aynı model: Q2_0, PQ2_0, TQ1_0, PTQ1_0, MTP başlığıyla | 6-8 GB |

[Kılavuz](docs/qwen36.md#the-dense-27b)

</details>

<details>
<summary><b>Flint</b> · sohbet ve araçlar · 7 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 11-80 GB |

[Kılavuz](docs/qwen36.md#flint)

</details>

<details>
<summary><b>Küçük modeller</b> · Ternary-Bonsai-2, Qwen3.5, Qwen3, LFM3-VL, OLMoE · 2 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Ternary-Bonsai-2** 27B, 9B, 4B (Prism ML) | Q2_0, TQ1_0, Q8_0, BF16 | 1-15 GB |
| **Qwen3.5** 9B, 4B, 2B, 0.8B (Unsloth) | UD-IQ2_XXS ile BF16 arası, her biri 22 sürüm | 0.3-18 GB |
| **Qwen3** 4B, 1.7B, 0.6B (Unsloth) | UD-IQ1_S ile BF16 arası, her biri 26 sürüm | 0.2-8 GB |
| **LFM3-VL-2B** (Liquid AI, görseller) | Q4_0, Q4_K_M, Q5_K_M, NVFP4, Q6_K, Q8_0, BF16, F16 | 1-3.5 GB |
| **OLMoE-1B-7B** (AllenAI) | Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_0, Q4_K_S, Q4_K_M, Q5_0, Q5_K_S, Q5_K_M, Q6_K, Q8_0, F16 | 3-14 GB |

[GGUF kılavuzu](docs/gguf.md)

</details>

**Belleğinizden daha büyük**

<details>
<summary><b>Qwen3.8-Flash-Next</b> · sohbet ve araçlar · 16 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 66-354 GB |
| **ISTA-DASLab** GSQ-RCO | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S; kod için Coder IQ1_M | 58-84 GB |
| **Qwen** | FP8, orijinal | 186 GB |
| **Daha hızlı yanıtlar** | MTP başlığı, DFlash2 taslak üreticisi (incoai) |  |

[Kılavuz](docs/qwen38.md)

</details>

<details>
<summary><b>DeepSeek V4 Flash</b> · sohbet ve araçlar, en fazla 1M token bağlam · 16 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_M, UD-Q3_K_XL, UD-IQ4_NL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q8_K_XL | 83-162 GB |
| **REAP 150B** (puwaer, daha az uzman) | Q2_K, IQ3_XXS, Q3_K_M, MXFP4_MOE; veya FP4 ve FP8 denetim noktası | 62-85 GB |
| **DeepSeek** | FP4 ve FP8, orijinal | 167 GB |

[Kılavuz](docs/deepseek-v4.md)

</details>

<details>
<summary><b>DeepSeek V4.1 Flash</b> · sohbet, görseller ve araçlar, 552B</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** (1214 ve 1017) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL, Q8_0, BF16 | engram tablosuyla 233-699 GB |
| **ISTA-DASLab** GSQ-RCO (1214) | IQ1_S, IQ1_M, IQ2_XXS | 104-139 GB ve engram tablosu (111 GB, diskten okunur) |
| **ISTA-DASLab** GSQ-RCO (1017) | IQ1_M, IQ2_XXS, IQ2_XS; kod için Coder IQ2_XXS | 72-155 GB |

[Kılavuz](docs/deepseek-v41.md)

</details>

<details>
<summary><b>GLM-5.2/5.3 ve GLM-5.3-Flash</b> · sohbet ve araçlar · 16 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth**: GLM-5.3-Flash | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 93-642 GB |
| **Unsloth**: GLM-5.3 | UD-IQ1_S, UD-IQ1_M, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 217-1508 GB |
| **Unsloth**: GLM-5.2 | UD-IQ1_S ile BF16 arası, 22 sürüm | 217-1508 GB |
| **colibri** | GLM-5.3 ve GLM-5.2 int4 olarak, GLM-5.2 MTP başlığıyla | 419-429 GB |

[GLM-5.3-Flash kılavuzu](docs/glm53-flash.md)

</details>

<details>
<summary><b>MiMo-V2.6 Flash ve Pro</b> · sohbet, görseller ve araçlar · 16 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **ggml-org** | Flash: Q2_K_S, Q2_K, MXFP4. Pro: Q2_K, MXFP4 | 106-554 GB |
| **Blaze-Workshop** | Flash: IQ2_XXS, IQ2_S, MXFP4 | 109-170 GB |
| **Xiaomi** | Flash ve Pro, orijinaller | 172 GB, 564 GB |

[Kılavuz](docs/mimo.md)

</details>

<details>
<summary><b>Kimi K3 ve K3.1 Pro</b> · sohbet ve araçlar, 2.8T parametre · 32 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth**: Kimi K3 | UD-Q1_0, UD-TQ1_0, UD-TQ2_0, UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-Q4_K_XL, UD-Q8_K_XL | 466-1561 GB |
| **Moonshot** | K3 ve K3.1 Pro, orijinaller | 1561 GB |

[Kılavuz](docs/kimi_k3.md)

</details>

<details>
<summary><b>Inkling, Inkling-Small ve Inkling-2-Small</b> · sohbet, görseller ve araçlar</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth**: Inkling-2-Small | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, Q8_0, UD-Q8_K_XL | 172-484 GB |
| **Unsloth**: Inkling-Small | UD-IQ1_S ile BF16 arası, 23 sürüm | 75-527 GB |
| **colibri** | Inkling int4 olarak; Inkling-2-Small, NVFP4 sürümünden int4 olarak | 514 GB |

[Kılavuz](docs/inkling.md)

</details>

<details>
<summary><b>NemoChonk-Nano</b> · sohbet ve görseller, 95B</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL | 27-58 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 28-40 GB |
| **Mistral** | sürüm, bir kez int4'e dönüştürülmüş | 51 GB |

[Kılavuz](docs/nemochonk.md)

</details>

<details>
<summary><b>Mistral-Large-4, Muse Spark Open, Hy4-Flash, Ergo</b> · en büyükler</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth**: Mistral-Large-4 (1T, görseller) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 233-2099 GB |
| **Unsloth**: Muse Spark Open (816B) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_S, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL | 176-506 GB |
| **AngelSlim**: Hy4-Flash (220B, görseller) | IQ2_AH, Q3_K, Q4_K_M, Q8_0, SPARK 4-bit derlemeleri | 135-168 GB |
| **antirez**: Ergo (1.1T) | IQ2_XXS, Q2_K ile | 368 GB |

[Mistral-Large-4 kılavuzu](docs/mistral-large4.md) · [Ergo kılavuzu](docs/ergo.md)

</details>

**Görseller, konuşma ve kararlar**

<details>
<summary><b>Qwen-Image-2.1 ve Turbo sürümü</b> · metinden görseller · 12 GB'den itibaren</summary>

| Kaynak | Sürümler | İndirme |
| --- | --- | --- |
| **Unsloth** | Q2_K, Q3_K_S, Q3_K_M, Q3_K_XL, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q6_K_XL, Q8_0, F16, her iki model | 2.5-14 GB ve bir metin kodlayıcı |
| **Qwen** | orijinaller | 33 GB |

[Kılavuz](docs/qwen-image.md)

</details>

<details>
<summary><b>Laya, GLiNER2.5-Decide, Clef</b> · bir soruyu olasılıkla yanıtlar</summary>

Sınıflandıran, ayıklayan veya karar veren küçük modeller, [System One](docs/systemone.md) üzerinden.

</details>

<details>
<summary><b>Qwen3-ASR</b> · konuşmadan metne, 1.7B ve 0.6B</summary>

Whisper tarzı bir ses kodlayıcı ve Qwen3 çözücü; BF16 sürümünden veya bir Q8_0 GGUF'den CPU üzerinde çalışır ve
`POST /v1/audio/transcriptions` adresinde sunulur.

</details>

Hangisinin sığacağından emin değil misiniz? [Bilgisayarınız için bir model seçin](docs/guide.md#which-model-for-my-machine).

<a id="gpus"></a>

## Donanım

| Donanım | Sistemler | Kılavuz |
| --- | --- | --- |
| **Grafik kartı yok**: her motor CPU üzerinde çalışır | Windows, Linux, macOS | [CPU](docs/guide.md#no-gpu-needed) |
| **NVIDIA** GeForce RTX, RTX PRO ve veri merkezi kartları (CUDA) | Windows, Linux | [CUDA](docs/cuda.md) · [Windows](docs/windows.md) |
| **Vulkan 1.2 destekleyen herhangi bir GPU**: AMD, Intel, NVIDIA, tümleşik veya ayrık | Windows, Linux | [Vulkan](docs/vulkan.md) |
| **AMD** Radeon ve Instinct, ROCm ile (HIP) | Linux, Windows | [HIP](GPU_BACKENDS.md) |
| **Intel** Arc Pro B-series, Arc B-series, Data Center GPU Max (SYCL) | Linux | [SYCL](docs/sycl.md) |
| **Apple Silicon** (Metal) | macOS | [Mac](docs/metal.md) |
| **NVIDIA DGX Spark** | Linux ARM64 | [DGX Spark](docs/dgx-spark.md) |

Hızlı bir NVMe sürücü en çok büyük modellere yarar: onlarda hızı disk belirler.

<a id="use-it-from-other-apps"></a>

## Uygulamalar

**Claude Code · Codex CLI · opencode · pi · aider · Cline · Continue** ve OpenAI veya Anthropic
API konuşan her şey.

Uygulamanızın ayarlarını görmek için **`colibri connect`** çalıştırın. [API](docs/api.md) · [MCP sunucusu](docs/MCP_SERVER.md)

**Open WebUI**, `coli gateway` üzerinden colibri'de çalışır: [Open WebUI](docs/openwebui.md).

## Yardım

[Kılavuz](docs/guide.md) · [Tüm kılavuzlar](docs) · [Bir şeyler ters giderse](docs/guide.md#if-something-goes-wrong) ·
[Hata bildirin](https://github.com/JustVugg/colibri/issues/new/choose) · [Discord](https://discord.gg/RXV83nSZdk) ·
[Benchmark'lar](docs/guide.md#benchmarks) · [Nasıl çalışır](docs/guide.md#how-it-works) · [Katkıda bulunun](CONTRIBUTING.md)

<a id="supporting-the-project"></a>

## colibri desteği

<p align="center">
  <a href="https://www.buymeacoffee.com/justvugg"><img src="https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff" alt="Bana bir kahve ısmarla" height="40"></a>
</p>

colibri, bir dizüstü bilgisayarda tek kişilik bir proje olarak başladı. Depoya yıldız verin ve paylaşın; ölçümlerinizi bir
[performans raporuyla](https://github.com/JustVugg/colibri/issues/new/choose) gönderin: gerçek makinelerden gelen sayılar bu
projeyi her şeyden daha çok ilerletir.

## Teşekkürler

colibri bir motordur; çalıştırdığı zihinler bir armağandır. Ağırlıklarını
açık olarak yayımlayan ekiplere teşekkürler: **Z.ai** (GLM), **Moonshot AI** (Kimi),
**Alibaba Qwen**, **DeepSeek**, **Xiaomi** (MiMo), **Thinking Machines**
(Inkling), **Allen AI** (OLMoE), **Convai Innovations** (Laya), **fastino**
(GLiNER2.5-Decide) ve **Cloudflare** (Clef); dönüştürülmüş kapsayıcıları
yayımlayanlara; ve karşılaştırma ölçümü yapan, bisect ile hata ayıklayan, bir atlas koşusunu
yineleyen veya yama gönderen her katkıda bulunana. Bu depodaki üçüncü taraf kod
ve lisansları: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Projenin uzman yerleştirme, sıkıştırma ve yönlendirme deneyleri de
aşağıdaki açık araştırma ve sistem çalışmalarındaki fikir ve kanıtlara dayanır:

- Çıktıya duyarlı ve alana özgü uzman önemi için
  [REAP](https://github.com/CerebrasResearch/reap) ve
  [EASY-EP](https://github.com/RUCAIBox/EASYEP).
- Benzerliğe dayalı uzman yeniden yönlendirmesi için
  [SERE](https://github.com/JL-Cheng/SERE) ve önbellek yerelliğine duyarlı
  yönlendirici ince ayarı için [ReMoE](https://github.com/BUAA-OSCAR/ReMoE).
- Yönlendirme güdümlü uzman birleştirme ve sıkıştırma için
  [MC-SMoE](https://github.com/UNITES-Lab/MC-SMoE).
- Paylaşılan uzman tabanları ve düşük ranklı uzman farkları için
  [MoBE](https://github.com/inclusionAI/MoBE) ve
  [D²-MoE](https://github.com/lliai/D2MoE).
- Hibrit CPU/GPU uzman zamanlaması için
  [HybriMoE](https://github.com/PKU-SEC-Lab/HybriMoE), uzman iletişimini
  hesaplamayla örtüştürmek için [ScMoE](https://arxiv.org/abs/2404.05019) ve
  dağıtık, isteğe bağlı uzman yükleme için
  [OD-MoE](https://arxiv.org/abs/2512.03927).
- Karşılaştırmaları yeniden üretilebilir kılan açık çıkarım sistemleri ve
  uzman boşaltma çalışmaları için [vLLM](https://github.com/vllm-project/vllm),
  [llama.cpp](https://github.com/ggml-org/llama.cpp) ve
  [kTransformers](https://github.com/kvcache-ai/ktransformers).

Motor yalnızca fikirlere değil, somut mühendislik çalışmasına da dayanır. Bunların
her biri bugün kodda kullanılıyor veya yeniden uygulanıyor:

- [safetensors](https://github.com/huggingface/safetensors): her motorun okuduğu
  kapsayıcı (`c/st.h`), fp8 ve I64 dtype'ları dahil.
- [tiktoken](https://github.com/openai/tiktoken): `c/tok.h`, onun
  `byte_pair_encode` işlevini birebir yeniden uygular; birleşimi en düşük vocab id'ye
  sahip bitişik çifti birleştirir, böylece tiktoken'dan türetilmiş bir sözlük merges listesi gerektirmez.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): `c/grammar.h` içindeki GBNF
  dilbilgisi alt kümesi onun sözdizimini ve set-of-stacks PDA'sını izler; Metal
  yolu da onun `newBufferWithBytesNoCopy` yerleşiklik hilesini ödünç alır.
- [vLLM](https://github.com/vllm-project/vllm): motorun konum konum eşlediği
  çıktı semantiği için referans (örneğin son normun LM head'e göre nereye
  düştüğü).
- [transformers](https://github.com/huggingface/transformers): kahin:
  CI, rastgele başlatılmış bir modeli ona karşı token token yeniden üretir.
- [DietGPU](https://github.com/facebookresearch/dietgpu): deneysel sıkıştırılmış
  uzman katmanının (`COLI_ANS`) arkasındaki GPU ANS codec'i.
- [rocWMMA](https://github.com/ROCm/rocWMMA): HIP arka ucu, CUDA'nın
  `nvcuda::wmma` fragment/mma_sync API'sini buna eşler (`c/backend_gpu_compat.h`);
  tek bir .cu kaynağının her iki üretici için de derlenmesini sağlayan budur.

## Lisans

Apache 2.0, Copyright 2026 Vincenzo Fornaro. Bkz. [LICENSE](LICENSE) ve [NOTICE](NOTICE). Her model, yazarlarının verdiği lisansı korur (GLM-5.2 ağırlıkları Z.ai tarafından MIT altında yayımlanır; Qwen-Image-2.1 yalnızca ticari olmayan kullanım içindir).

## Topluluk macOS uygulaması

[Colibri for macOS](https://github.com/Satoru-ita/colibri-macos), macOS 26 veya sonrasını çalıştıran Apple Silicon Mac'ler için bağımsız olarak sürdürülen bir SwiftUI istemcisidir. [Sürümleri](https://github.com/Satoru-ita/colibri-macos/releases) uygulamayı ve kurulum bilgilerini içerir.
