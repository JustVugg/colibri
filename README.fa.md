![colibrì: موتور کوچک، مدل‌های عظیم](assets/colibri-logo.svg)

[![وب‌سایت](https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb)](https://justvugg.github.io/colibri)
[![آخرین نسخه](https://img.shields.io/github/v/release/JustVugg/colibri?color=2ea043)](https://github.com/JustVugg/colibri/releases)

[**وب‌سایت**](https://justvugg.github.io/colibri) · [**Discord**](https://discord.gg/RXV83nSZdk) · **فارسی** · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [Italiano](README.it.md) · [日本語](README.ja.md) · [Bahasa Indonesia](README.id.md) · [Português (Brasil)](README.pt-BR.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

**موتور کوچک، مدل‌های عظیم.** نرم‌افزار colibri مدل‌های بسیار بزرگ و متن‌باز را روی همان رایانه‌ای اجرا می‌کند که اکنون در اختیار دارید. یک مدل ترکیبی از متخصص‌ها (Mixture of Experts یا MoE) با صدها میلیارد پارامتر، برای تولید هر توکن فقط از بخش کوچکی از پارامترهای خود استفاده می‌کند. بنابراین colibri آن بخش را در RAM نگه می‌دارد و بقیه، یعنی متخصص‌ها (experts)، را هنگام نیاز مدل از دیسک می‌خواند. پیاده‌سازی کاملاً با C، یک فایل برای هر خانواده مدل و بدون نیاز به GPU.

در حال حاضر، سیزده موتور قابل اجرا هستند. ده موتور برای مدل‌های زبانی‌اند: **GLM-5.2/5.3** (که **Mistral-Large-4** را هم اجرا می‌کند)، **GLM-5.3-Flash**، **Inkling**، **Kimi K3** (و K3.1 Pro)، **DeepSeek V4 Flash**، **DeepSeek V4.1 Flash**، **MiMo-V2.6 Flash** (و Pro)، **Qwen3.8-Flash-Next** (که **Qwen4-35B-A3B** را هم اجرا می‌کند)، **Qwen3.6** (که Qwen3-Coder، مدل متراکم Qwen3.8-27B، **Flint**، **Muse Spark Open** و **LFM3-VL** را هم اجرا می‌کند) و **OLMoE**. یک موتور برای تولید تصویر به کار می‌رود: **Qwen-Image-2.1**. دو موتور نیز برای تصمیم‌گیری به کار می‌روند: **Laya** و **GLiNER2.5-Decide**؛ مدل تصمیم‌گیری سوم، **Clef**، روی موتور Qwen3.6 اجرا می‌شود. مدل‌های زبانی همچنین فایل‌های GGUF منتشرشده را بدون تغییر می‌خوانند ([GGUF](docs/gguf.md)): روی CPU، هر GPU از طریق Vulkan و کارت‌های NVIDIA از طریق CUDA. **Hy4-Flash**، **Ergo**، **NemoChonk-Nano** و **Qwen3-ASR** (گفتار به متن) نیز پشتیبانی می‌شوند. [کدام مدل برای رایانه من مناسب است؟](#which-model-for-my-machine)

```
$ ./coli chat
  colibri v2.5.0 · GLM-5.2 · 744B MoE · int4 · streaming CPU
  ✓ ready in 32s · resident 9.9 GB
  › ciao!
  ◆ Ciao! Come posso aiutarti oggi?
```

[![برای من یک قهوه بخر](https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff)](https://www.buymeacoffee.com/justvugg)

این پروژه رایگان و متن‌باز است. اگر این نرم‌افزار در رایانه شما جای خودش را پیدا کرده و برایتان مفید بوده است، با خرید یک قهوه می‌توانید به تأمین هزینه توسعه موتور بعدی و افزایش سرعت آن کمک کنید.

<a id="get-started"></a>
<a id="the-one-step-way"></a>

## شروع کار در یک مرحله

حداقل به رایانه‌ای با **۸ GB حافظه RAM** نیاز دارید (۱۶ GB یا بیشتر بهتر است)، برای کوچک‌ترین مدل **۲۲ GB فضای خالی دیسک** و یک اتصال اینترنت. داشتن کارت گرافیک اختیاری است.

**Windows**

1. در این صفحه روی **Code** و سپس **Download ZIP** کلیک کنید و فایل را از حالت فشرده خارج کنید.
2. در پوشه استخراج‌شده، روی **`START-HERE.bat`** دوبار کلیک کنید. اگر Python نصب نباشد، برنامه نصب آن را به شما پیشنهاد می‌دهد.

**Linux** (Ubuntu و Debian؛ توزیع‌های دیگر نیز بسته‌های مشابهی با نام‌های مخصوص خود دارند)

```bash
sudo apt install git python3 build-essential
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

**macOS** (با [Homebrew](https://brew.sh))

```bash
xcode-select --install
brew install libomp git python
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

فقط به یک پرسش پاسخ می‌دهید: کدام مدل؟ سپس با فشردن Enter، پیشنهاد پذیرفته می‌شود و فرایند راه‌اندازی آغاز می‌شود:

1. **رایانه شما را بررسی می‌کند**: RAM، فضای خالی دیسک، CPU و GPUها؛
2. **مدلی را پیشنهاد می‌دهد که روی سخت‌افزار شما بهترین عملکرد را دارد**: پهنای‌باند RAM را اندازه‌گیری می‌کند (دو ثانیه)، حافظه و پهنای‌باند هر کارت گرافیک و نوع دیسک را می‌خواند و سرعت رمزگشایی (decode) هر مدل را روی backend مورد استفاده آن تخمین می‌زند (تماماً روی کارت، نیمی روی کارت و نیمی در RAM، در RAM یا به‌صورت جریانی از دیسک). گزینه پیش‌فرض، قدرتمندترین مدلی است که روان اجرا می‌شود و منو تخمین سرعت هر مدل را نشان می‌دهد؛
3. **موتور را آماده می‌کند**: اگر کامپایلر موجود باشد، موتور را برای رایانه شما می‌سازد؛ در غیر این صورت، نسخه از پیش ساخته‌شده را دانلود می‌کند که روی CPU و نیز در Linux و Windows با معماری x86-64 روی GPU مبتنی بر Vulkan اجرا می‌شود. اگر به‌صرفه باشد، برای GPU شما هم می‌سازد: در Linux برای کارت NVIDIA، در صورت نصب بودن CUDA toolkit، از CUDA استفاده می‌کند و در غیر این صورت Vulkan. برای GPU مجزا همیشه این کار را انجام می‌دهد؛ برای GPU یکپارچه که RAM مشترکی با CPU دارد، فقط برای مدل‌هایی که اندازه‌گیری‌ها نشان داده‌اند در آن سریع‌ترند (Qwen3.6، Qwen3-Coder و Qwen3.8-Flash-Next). اگر بسته‌ای نصب نباشد، فرمان دقیق نصب آن را چاپ می‌کند و کار را با CPU ادامه می‌دهد؛ پس از نصب بسته، راه‌اندازی را دوباره اجرا کنید تا موتور برای GPU ساخته شود؛
4. **مدل را دانلود می‌کند** و روند دانلود و امکان ادامه‌دادن آن را نشان می‌دهد: هر زمان بخواهید، می‌توانید آن را متوقف کنید؛ با اجرای دوباره، دانلود از همان نقطه ادامه پیدا می‌کند؛
5. **نرم‌افزار colibri را اجرا می‌کند و گفت‌وگو را در مرورگر باز می‌کند** و نشانی‌هایی را چاپ می‌کند که برنامه‌های دیگر می‌توانند از آن‌ها استفاده کنند:

```
Starting colibri
  Browser:             http://127.0.0.1:8000/
  OpenAI base URL:     http://127.0.0.1:8000/v1
  Anthropic base URL:  http://127.0.0.1:8000
  stop: press Ctrl+C here (or close this window)
```

**دفعه بعد**، دوباره `START-HERE.bat` یا `./start-here.sh` را اجرا کنید: نرم‌افزار بلافاصله و بدون دانلود یا ساخت مجدد موتور شروع به کار می‌کند. فرمان `c/coli status` وضعیت نصب و اجرا را نشان می‌دهد و فرمان `c/coli stop` برنامه را متوقف می‌کند (در Windows از `c\coli.cmd status` و `c\coli.cmd stop` استفاده کنید).

گزینه‌ها را پس از `./start-here.sh` یا `START-HERE.bat` قرار دهید:

| گزینه | توضیحات |
|---|---|
| `--list` | همه مدل‌ها را با مشخصات این رایانه مقایسه می‌کند و توضیح می‌دهد چرا بعضی مدل‌ها مناسب نیستند |
| `--model ID` | مدل مشخص‌شده را نصب می‌کند (شناسه‌ها در [جدول‌های زیر](#which-model-for-my-machine) آمده‌اند) |
| `--yes` | بدون پرسیدن سؤال، پیشنهاد را می‌پذیرد |
| `--dir DIR` | مدل‌ها را روی دیسک دیگری ذخیره می‌کند (مسیر پیش‌فرض `~/colibri-models` است) |
| `--backend vulkan`، `cuda` یا `cpu` | ساخت موتور را به‌صورت دستی انتخاب می‌کند؛ گزینه `--no-gpu` معادل `--backend cpu` است |
| `--model-dir DIR` | از مدلی استفاده می‌کند که قبلاً دانلود کرده‌اید |
| `--reconfigure` | امکان انتخاب مدل دیگری را فراهم می‌کند |

جزئیات هر مرحله: [docs/quickstart.md](docs/quickstart.md#the-one-step-way).

### اگر مشکلی پیش آمد

| آنچه مشاهده می‌کنید | کاری که باید انجام دهید |
|---|---|
| دانلود متوقف شده است | همان دستور را دوباره اجرا کنید؛ دانلود از همان بخشی که روی دیسک ذخیره شده است ادامه پیدا می‌کند. |
| پیام `to use the GPU through ..., first run: <command>` نمایش داده می‌شود | ابتدا دستور نمایش‌داده‌شده را اجرا کنید و سپس فرایند راه‌اندازی را دوباره اجرا کنید؛ موتور برای استفاده از GPU دوباره ساخته می‌شود و فایل‌ها مجدداً دانلود نمی‌شوند. |
| پیام `the ... build failed` نمایش داده می‌شود؛ برای مثال، خطای `Unsupported gpu architecture`، زمانی که نسخه نصب‌شده CUDA Toolkit دیگر از کارت گرافیک پشتیبانی نمی‌کند | فرایند راه‌اندازی ابتدا سازگاری Toolkit با کارت گرافیک را بررسی می‌کند و در صورت نیاز، همراه با توضیح دلیل، به‌طور خودکار Vulkan را انتخاب می‌کند. اگر ساخت موتور همچنان ناموفق باشد، گزینه بعدی را پیشنهاد می‌دهد (ابتدا Vulkan و سپس CPU). دستور `./start-here.sh --backend vulkan` استفاده از Vulkan را اجباری می‌کند؛ گزینه `--no-gpu` نیز اجرای برنامه روی CPU را انتخاب می‌کند. |
| فضای خالی موردنیاز برای دانلود، `N GB` است | گزینه `--dir` را همراه با مسیر پوشه‌ای روی دیسکی با فضای بیشتر وارد کنید. |
| در WSL، پوشه مدل‌ها در مسیر `/mnt/c` قرار دارد | پوشه را روی دیسک لینوکس نگه دارید (مسیر پیش‌فرض `~/colibri-models`)؛ سرعت مسیر `/mnt/c` چندین برابر کمتر است. |
| مخزن را به‌روزرسانی کرده‌اید (`git pull`) | دستور `./start-here.sh` را دوباره اجرا کنید؛ اگر کد منبع تغییر کرده باشد، موتور دوباره ساخته و سپس اجرا می‌شود. |
| با مورد دیگری روبه‌رو شده‌اید | دستور `c/coli logs -n 50` گزارش رویدادهای سروری را نشان می‌دهد که در پس‌زمینه اجرا شده است (سروری که در حالت پیش‌زمینه اجرا شده باشد، گزارش را در همان ترمینال نمایش می‌دهد). دستور `c/coli logs --install` نیز گزارش فرایند راه‌اندازی را نشان می‌دهد. همراه با آخرین خطوطی که فرایند راه‌اندازی نمایش داده است، یک [گزارش خطا (Issue)](https://github.com/JustVugg/colibri/issues) ثبت کنید. |

### از دستیار هوش مصنوعی خود بخواهید آن را راه‌اندازی کند

اگر از یک دستیار برنامه‌نویسی هوش مصنوعی استفاده می‌کنید، می‌تواند تمام این مراحل را برای شما انجام دهد. این درخواست را برایش بفرستید:

> Set up colibri on this machine following docs/AI_SETUP.md from https://github.com/JustVugg/colibri

فایل [docs/AI_SETUP.md](docs/AI_SETUP.md) تمام مراحل را در قالب فرمان‌هایی همراه با نتیجه قابل‌خواندن برای ماشین در اختیار دستیار می‌گذارد و به آن می‌گوید پیش از دانلود مدل یا نصب بسته سیستمی از شما اجازه بگیرد. دستیارهایی که از Model Context Protocol پشتیبانی می‌کنند، می‌توانند به‌جای آن از سرور MCP نرم‌افزار colibri استفاده کنند: فرمان `coli mcp` ابزارهایی برای تشخیص سخت‌افزار، پیشنهاد مدل، نصب، اجرا، توقف و بررسی وضعیت فراهم می‌کند ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)).

### یا به‌صورت دستی

برای انتخاب مستقل هر مرحله (نسخه از پیش ساخته‌شده یا ساخت از کد منبع، انتخاب هر مدلی از جدول‌های زیر و سپس اجرای `coli chat`، `coli web` یا `coli serve`)، بخش [نصب دستی](#install-by-hand) یا راهنمای [شروع سریع](docs/quickstart.md) را که مراحل هر پلتفرم را قدم‌به‌قدم توضیح می‌دهد، ببینید.


## این پروژه چیست و چرا ساخته شده است؟

یک مدل ترکیبی از متخصص‌ها (MoE) روی دیسک حجم بسیار زیادی دارد، اما برای تولید هر توکن فقط بخش کوچکی از آن به کار می‌رود. GLM-5.2 دارای 744B پارامتر است، برای هر توکن حدود 40B پارامتر را به کار می‌گیرد و تنها حدود 11 GB از این پارامترها از یک توکن به توکن بعدی تغییر می‌کنند: متخصص‌های مسیریابی‌شده (routed experts).

![در هر توکن فقط حدود 5.4% از پارامترها فعال هستند](docs/media/sparse.png)

بنابراین لازم نیست کل مدل در حافظه سریع جا بگیرد؛ مهم این است که **هر بخش در جای مناسب قرار بگیرد**. بخش متراکم مدل (attention، متخصص‌های مشترک و embeddingها) در RAM می‌ماند. متخصص‌های مسیریابی‌شده روی دیسک قرار دارند و هرگاه router آن‌ها را درخواست کند، از طریق cacheای که یاد می‌گیرد کار شما از کدام متخصص‌ها استفاده می‌کند، خوانده می‌شوند. اگر GPU وجود داشته باشد، متخصص‌هایی که بیشترین استفاده را دارند و لایه‌های متراکم روی آن قرار می‌گیرند. محل قرارگیری وزن‌ها بر سرعت تولید پاسخ اثر می‌گذارد، نه بر اینکه کدام وزن‌ها یا کدام تصمیم‌های router پاسخ را تولید می‌کنند.

هدف این است که مدل‌هایی با این ابعاد روی سخت‌افزاری اجرا شوند که کاربران از قبل در اختیار دارند و فرایند کار آن‌ها نیز قابل مشاهده باشد (نقشه متخصص‌ها در رابط گفت‌وگو، هر متخصص را هنگام فعال‌شدن نشان می‌دهد)؛ و موتور آن‌قدر کوچک بماند که هر کسی بتواند عملکردش را اندازه‌گیری و سریع‌ترش کند. این نرم‌افزار همچنین یک بستر پژوهشی متن‌باز است: هر بهینه‌سازی باید با اندازه‌گیری سرتاسری و تکرارپذیر ارزش خود را ثابت کند و سیاست پیش‌فرض هرگز دقت مدل یا معنای عملکرد router را بی‌سروصدا تغییر نمی‌دهد. کمبود حافظه سریع ممکن است سرعت را کاهش دهد، اما نباید تعریف خود مدل را پنهانی عوض کند. جزئیات در بخش [نحوه کار](#how-it-works) آمده است.

## کدام مدل برای رایانه من مناسب است؟

برنامه راه‌اندازی سرعت رمزگشایی هر مدل را روی رایانه شما تخمین می‌زند ([`c/model_fit.py`](c/model_fit.py)): تعداد بایت‌هایی که هر توکن می‌خواند، تقسیم بر پهنای‌باند حافظه‌ای که آن‌ها را تأمین می‌کند، به‌علاوه هزینه هر لایه که با سرعت‌های اندازه‌گیری‌شده در ادامه تنظیم شده است. سپس قدرتمندترین مدلی را پیشنهاد می‌کند که با سرعت روان، یعنی 20 tok/s یا بیشتر، رمزگشایی می‌کند؛ مدل‌های کندتر به‌تناسب فاصله از این آستانه امتیاز کمتری می‌گیرند. برای مدلی که متخصص‌ها را از دیسک به‌صورت جریانی می‌خواند، نصف مقدار تخمینی سرعت در نظر گرفته می‌شود. فرمان `./start-here.sh --list` همه مدل‌ها و تخمین عملکردشان روی رایانه شما را نشان می‌دهد. جدول‌ها از فهرست داخلی راه‌اندازی ([`c/setup_catalog.py`](c/setup_catalog.py)) پیروی می‌کنند؛ اندازه دانلودها همان مقادیری است که Hugging Face برای هر مخزن اعلام کرده است.

- **RAM** شامل دو عدد است: با حافظه کمتر از عدد اول، مدل اجرا نمی‌شود؛ از عدد دوم به بعد، مدل مطابق اندازه‌گیری‌ها اجرا خواهد شد.
- **GPU** نشان می‌دهد برنامه راه‌اندازی می‌تواند موتور را برای کدام نوع GPU بسازد ([GPUها](#gpus)). عبارت *Integrated too* یعنی از GPU یکپارچه نیز استفاده می‌کند؛ زیرا اندازه‌گیری‌ها نشان داده‌اند این موتورها روی آن سریع‌ترند. سایر موارد فقط از GPU مجزا استفاده می‌کنند.
- **اندازه‌گیری‌شده (Measured)** سرعت رمزگشایی مدل‌های گفت‌وگویی را روی دستگاه نام‌برده نشان می‌دهد. حروف به دستگاه‌هایی اشاره دارند که زیر جدول‌ها معرفی شده‌اند. خانه خالی یعنی هنوز کسی آن را اندازه‌گیری نکرده است.

**مدل‌های کوچک؛ اجرا از RAM**

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B**: chat with thinking and tools | `qwen36-35b` | 23 GB | 10 / 20 GB | CUDA, Vulkan (integrated too) | 6.0 tok/s on the CPU, 9.9 with Vulkan on the integrated GPU (A); 30.0 with CUDA (C) |
| **Qwen4-35B-A3B** UD-Q4_K_XL: chat with thinking, pictures and tools, its MTP head (unsloth's GGUF, [qwen38.md](docs/qwen38.md#qwen4-35b-a3b)) | `qwen4-35b` | 37 GB | 10 / 28 GB | CUDA, Vulkan | 78-106 tok/s with CUDA, 72-133 with the DFlash2 drafter, 61-65 with Vulkan; 9.6-13 on the CPU (D) |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS: the same in 3.25 bits a weight, 14 GB of weights for the card (ISTA-DASLab's GGUF) | `qwen4-35b-iq3` | 38 GB | 8 / 18 GB | CUDA, Vulkan | 105-132 tok/s with CUDA, 79-80 with Vulkan; the IQ2_S build 118-140 with CUDA (D) |
| Qwen3-Coder-30B-A3B UD-Q4_K_XL: code and tool calls, no thinking (unsloth's GGUF) | `qwen3-coder` | 17.7 GB | 8 / 18 GB | CUDA, Vulkan (integrated too) | 123.9-124.8 tok/s with CUDA, 107.5-109.0 with Vulkan (D); 26.1-27.5 on the CPU (A) |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL: 3-bit experts, for 16 GB | `qwen3-coder-q3` | 13.8 GB | 7 / 15 GB | CUDA, Vulkan (integrated too) | 28.9-30.4 tok/s on the CPU (A) |
| **Inkling-2-Mini** UD-Q4_K_XL: chat, pictures and tools, Apache 2.0 (unsloth's GGUF) | `inkling2-mini` | 18 GB | 6 / 21 GB | CUDA, Vulkan | 42.5-43.2 tok/s with CUDA, 40.1-41.1 with Vulkan, a 2.9K-token prompt at 1212 and 830 tok/s; 8.0-8.1 on the CPU (D) |
| Inkling-2-Mini UD-IQ2_XXS: the same with 2-bit experts, for 8 to 16 GB | `inkling2-mini-iq2` | 9 GB | 4 / 12 GB | CUDA, Vulkan | 47.7-49.3 tok/s with CUDA, 47.1-47.7 with Vulkan, the prompt at 942 and 810 tok/s; 8.4 on the CPU (D) |
| **Ternary-Bonsai-2.5-27B**: Qwen3.8-27B with every weight -1, 0 or +1, thinking and tools, its MTP head, Apache 2.0 (Prism ML's GGUF, [gguf.md](docs/gguf.md#prism-mls-ternary-files-prismhadamard)) | `bonsai-27b` | 7.9 GB | 10 / 12 GB | CUDA, Vulkan | 6.8-7.5 tok/s on the CPU, 9.2-14.8 with its MTP head (A); 29.8-41.5 with CUDA, 44.3-74.7 with its MTP head, 17.9-21.6 with Vulkan, 17.6-30.6 with its MTP head (D) |
| **Qwen3.8-27B** UD-Q4_K_XL: dense, thinking and tools, its MTP head (unsloth's GGUF) | `qwen38-27b` | 18 GB | 20 / 24 GB | CUDA, Vulkan | 39.4-57.5 tok/s with CUDA, 18.5-26.9 with Vulkan (D); 5.3-7.8 on the CPU (A) |
| Qwen3.8-27B UD-IQ2_XXS: the same in 2-bit weights with its MTP head, for 8 to 12 GB cards | `qwen38-27b-iq2` | 9 GB | 10 / 12 GB | CUDA, Vulkan | 46.4-71.9 tok/s with CUDA, 15.8-18.6 with Vulkan on 12 GB (D); 7.3-10.3 on the CPU (A) |
| **Flint** UD-Q4_K_XL: 40B MoE, 2.5B active, text and tools, Apache 2.0 (unsloth's GGUF) | `flint` | 25 GB | 8 / 28 GB | CUDA, Vulkan | 87.6-90.6 tok/s with CUDA, 69.4-82.3 with Vulkan (D); 9.9-18.8 on the CPU (A) |
| Flint UD-Q3_K_XL: 3-bit experts, for 16 to 24 GB of RAM | `flint-q3` | 18 GB | 7 / 21 GB | CUDA, Vulkan | 115.8-119.2 tok/s with CUDA, 102.1-106.9 with Vulkan, a 2.5K-token prompt at 2995 and 2656 tok/s (D); 16.6-24.3 on the CPU (A) |
| Ternary-Bonsai-2-9B: the same at 9B | `bonsai-9b` | 2.6 GB | 4 / 6 GB | CUDA, Vulkan | 100.9-105.2 tok/s with CUDA, 56.8-60.5 with Vulkan (D); 21.6-23.3 on the CPU (A) |
| Ternary-Bonsai-2-4B: the same at 4B | `bonsai-4b` | 1.2 GB | 3 / 4 GB | CUDA, Vulkan | 175.7-183.0 tok/s with CUDA, 109.2-110.6 with Vulkan (D); 34.8-39.2 on the CPU (A) |
| **Qwen-Image-2.1**: text to picture, non-commercial licence; with less RAM, [its GGUFs](docs/qwen-image.md#gguf-unsloth): 10 GB on disk, a 5.9 GB peak | `qwen-image-2.1` | 33 GB | 12 / 18 GB | CUDA, Vulkan | one 768x512 picture in 2 min 40 s (8 Zen 4 cores, CPU); its int8 transformer 0.79 s a 512x512 step with CUDA (D) |

**مدل‌های بزرگ؛ متخصص‌های آن‌ها به‌صورت جریانی از دیسک خوانده می‌شوند** (سرعت به دیسک وابسته است: درایو سریع NVMe بیشترین کمک را می‌کند)

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| DeepSeek V4 Flash REAP 150B: 132 of the 256 experts | `deepseek-v4-flash-reap` | 85 GB | 16 / 32 GB | CUDA, Vulkan | |
| **DeepSeek V4 Flash** (284B): tools | `deepseek-v4-flash` | 167 GB | 16 / 32 GB | CUDA, Vulkan | 0.93 tok/s with 32 GB (Ryzen 7 5800X), 1.24 with 63 GB (Ryzen 9 5950X), CPU only; 1.5-1.6 with CUDA (RTX 5080, 32 GB, two NVMe) |
| **MiMo-V2.6 Flash** (309B): vision and tools | `mimo-v2.6-flash` | 172 GB | 32 / 52 GB | CUDA, Vulkan | 2.34-3.37 tok/s (A, CPU) |
| **Qwen3.8-Flash-Next** (125B + 51B n-gram): vision and tools | `qwen38-flash-next` | 186 GB | 24 / 32 GB | CUDA, Vulkan (integrated too) | 1.91-2.56 tok/s with 32-96 experts per layer; 3.99 with the optional int4 experts (A, CPU) |
| **Qwen3.8-Flash-Next** UD-IQ2_XS: 2-bit experts and its MTP head (unsloth's GGUF) | `qwen38-flash-next-iq2xs` | 80 GB | 16 / 54 GB | CUDA, Vulkan (integrated too) | 55.8-56.6 tok/s with CUDA, 36.3-36.7 with Vulkan, half on the card; 7.5-8.2 on the CPU (D) |
| Qwen3.8-Flash-Next UD-IQ3_XXS: 3-bit experts and its MTP head (unsloth's GGUF) | `qwen38-flash-next-iq3` | 88 GB | 16 / 62 GB | CUDA, Vulkan (integrated too) | 41.5-41.6 tok/s with CUDA, 33.0-33.4 with Vulkan, half on the card (D) |
| **GLM-5.2** (744B): the reference model, with the MTP head | `glm-5.2` | 429 GB | 16 / 24 GB | CUDA, Vulkan | 0.05-0.1 tok/s cold on a 25 GB laptop; 1.83 on a 128 GB Ryzen AI Max+ 395; 9.0-9.2 on 6x RTX 5090 |
| GLM-5.3 (744B): the same engine, no MTP head | `glm-5.3` | 419 GB | 16 / 24 GB | CUDA, Vulkan | |
| **Inkling** (975B): int4 experts, bf16 dense weights | `inkling` | 514 GB | 120 / 128 GB as downloaded; 25 GB after a [dense conversion](docs/inkling.md) | CUDA, Vulkan | 0.25 tok/s (Ryzen 9 7900, 187 GB, RTX A6000) |
| MiMo-V2.6 Pro (1.02T): vision and tools | `mimo-v2.6-pro` | 564 GB | 54 / 64 GB | CUDA, Vulkan | 0.66-0.79 tok/s (A, CPU) |
| **Kimi K3** (2.8T): the largest | `kimi-k3` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | about 9.4 s per token, experts read at 6.3 GB/s |
| **Kimi K3.1 Pro** (2.8T): K3 with sparse attention past 2048 tokens | `kimi-k3.1-pro` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | |

**به‌صورت دستی: یک مرحله تبدیل یا آماده‌سازی پس از دانلود**

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **OLMoE** (7B): small, to learn the tools on | 14 GB, 7 GB after conversion to int8 | 8 GB | Vulkan | 22-23 tok/s (A, CPU) |
| **Ministral 3** (3B): dense, text only, new | 7.7 GB | 10 GB (estimate) | CPU, Vulkan | not measured |
| Qwen3.8-27B (dense): text and images | 56 GB, 51 GB after conversion | 20 GB in int4, 30 GB in int8 | Vulkan | 3.45 tok/s in int4, 2.1 in int8 (16-thread CPU server) |
| **GLM-5.3-Flash** (321B): vision and tools | 328 GB, converted shard by shard to 195 GB | 25 GB | CUDA, Vulkan | about 20 s per token warm, 44 s cold (6 cores, 25 GB, ordinary disk) |
| **DeepSeek V4.1 Flash** (552B): vision and tools, no conversion but a one-off preparation | 510 GB | about 18 GB plus the expert cache (24.8 GB peak with 8 per layer) | Vulkan | 0.21-0.24 tok/s (16-thread CPU server holding 68% of the experts) |

<a id="from-a-gguf"></a>

**از فایل GGUF: فایل‌های منتشرشده، بدون تغییر خوانده می‌شوند**

فرمان `./coli import` نخستین فایل یک مجموعه GGUF (همراه با بخش‌های دیگر آن در همان پوشه) را می‌گیرد و پوشه مدل را در کنار آن می‌سازد؛ سپس مانند هر مدل دیگری، مسیر آن پوشه را به `--model` می‌دهید ([gguf.md](docs/gguf.md)). هیچ تبدیلی انجام نمی‌شود و کوانتش دوباره صورت نمی‌گیرد: بلوک‌ها دقیقاً با همان قالبی اجرا می‌شوند که فایل دارد؛ از IQ1_S تا Q8_0، F16، BF16 و MXFP4. موتور همه مدل‌های گفت‌وگویی بالا نیز GGUF را می‌خواند ([معماری‌ها](docs/gguf.md#supported-architectures)). مدل‌های زیر با قالب GGUF عرضه شده‌اند:

| Model | GGUF | GPU | Measured |
|---|---|---|---|
| **Mistral-Large-4** (1T, 52B active): text, pictures, reasoning and tools | unsloth, UD-IQ1_S 233 GB | CUDA, Vulkan | 1.34-1.36 tok/s with CUDA, 1.16-1.17 with Vulkan (D) |
| **Muse Spark Open** (816B, 42B active): text and tools, under Meta's licence agreement | unsloth, UD-IQ1_S 176 GB to UD-Q4_K_XL 505 GB | CUDA, Vulkan | 1.55-1.58 tok/s with Vulkan, 1.34-1.40 with CUDA, 0.83-0.89 on the CPU (D) |
| **Inkling-2-Small** (594B, 17B active): text, pictures and tools, Apache 2.0 ([inkling.md](docs/inkling.md#inkling-2-small)) | unsloth, UD-IQ1_S 171.7 GB to UD-Q4_K_XL 354 GB, pictures through its mmproj; or our int4 g64 from the NVFP4 release | CUDA, Vulkan | UD-IQ1_S: 2.80-2.87 tok/s with CUDA, 2.75-2.82 with Vulkan (D) |
| **Inkling-2-Mini** (26.4B, 3.4B active, its middle layers three times): text, pictures and tools, Apache 2.0 ([inkling.md](docs/inkling.md#inkling-2-mini)) | unsloth, UD-IQ2_XXS 8.5 GB to UD-Q4_K_XL 17.6 GB, pictures through its mmproj; or our int4 g64 from the NVFP4 release | CUDA, Vulkan | UD-Q4_K_XL: 42.5-43.2 tok/s with CUDA, 40.1-41.1 with Vulkan, a 2.9K-token prompt at 1212 and 830 tok/s, 8.0-8.1 on the CPU (D) |
| **Flint** (40B, 2.5B active): text and tools, Apache 2.0 ([qwen36.md](docs/qwen36.md#flint)) | unsloth, UD-IQ1_M 11.4 GB to BF16 79.6 GB | CUDA, Vulkan | UD-Q4_K_XL: 87.6-90.6 tok/s with CUDA, 69.4-82.3 with Vulkan (D), 9.9-18.8 on the CPU (A) |
| **Qwen3.8-27B** (dense): text, thinking and tools, its MTP head ([qwen36.md](docs/qwen36.md#the-dense-27b)) | unsloth, UD-IQ2_XXS 7.2 GB to UD-Q4_K_XL 17.7 GB | CUDA, Vulkan | UD-Q4_K_XL with its head: 39.4-57.5 tok/s with CUDA, 18.5-26.9 with Vulkan (D), 5.3-7.8 on the CPU (A) |
| **Ternary-Bonsai-2.5-27B**, **2-9B**, **2-4B** (dense, every weight -1, 0 or +1): thinking and tools, Apache 2.0 ([gguf.md](docs/gguf.md#prism-mls-ternary-files-prismhadamard)) | Prism ML, Q2_0 1.2 GB (4B) to 7.9 GB (2.5-27B with its MTP head) | CUDA, Vulkan | 2.5-27B with its head: 44.3-74.7 tok/s with CUDA, 17.6-30.6 with Vulkan (D), 9.2-14.8 on the CPU (A) |
| **LFM3-VL-2B**: text, pictures and tools, LFM Open License | LiquidAI, QAD-Q4_0 to BF16 (or the checkpoint, converted) | CUDA, Vulkan | Q4_K_M: 235.1 tok/s with CUDA, 214.1 with Vulkan, 34.5 on the CPU (D) |
| **Qwen-Image-2.1** and its **Turbo**: text to picture, non-commercial licence ([qwen-image.md](docs/qwen-image.md#gguf-unsloth)) | unsloth, Q2_K 2.5 GB to F16 14.2 GB, with a Qwen3-VL-8B-Instruct GGUF as the text encoder | CUDA, Vulkan | Turbo Q4_K_M, 1024x1024 in 8 steps: 24 s with CUDA (1.6 s a step), 47 s with Vulkan (4.2 s a step) (D); at 512x512 8.4-9.3 s a step on the CPU (A) |
| **Qwen4-35B-A3B** (35B, 3B active, a 20B n-gram table): text, pictures, thinking and tools ([qwen38.md](docs/qwen38.md#qwen4-35b-a3b)) | unsloth, UD-IQ1_M 22 GB to Q8_0 60 GB with the n-gram table; ISTA-DASLab's GSQ-RCO, IQ2_S 13.4 GB to IQ3_S 16.6 GB, the n-gram table apart (BF16 41 GB or Q8_0 22 GB, linked on import); pictures through its mmproj | CUDA, Vulkan | UD-Q4_K_XL: 78-106 tok/s with CUDA, 61-65 with Vulkan, 9.6-13 on the CPU (D) |
| **Qwen3-Coder-30B-A3B**: code and tool calls, Apache 2.0 ([qwen36.md](docs/qwen36.md#unsloths-ggufs-the-setups-qwen3-coder)) | unsloth, UD-IQ1_S 8.9 GB to UD-Q8_K_XL 36.0 GB | CUDA, Vulkan | UD-Q4_K_XL: 123.9-124.8 tok/s with CUDA, 107.5-109.0 with Vulkan (D), 26.1-27.5 on the CPU (A) |

مدل‌های بزرگ‌ترِ جدول‌های بالا، در قالب GGUF و روی همان دستگاه: [بنچمارک‌ها](#large-models-on-the-same-machine).

**مدل‌های تصمیم‌گیری** (به پرسش‌های [System One](#system-one-a-decision-with-a-probability) پاسخ می‌دهند و برای گفت‌وگو طراحی نشده‌اند)

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **Laya** (Convai Innovations), English | 0.85 GB | 1.7 GB | CPU, CUDA | 219 ms for one question, 882 ms for three (B); twelve in 0.69 s with CUDA, 11.4-13.0 s on the CPU (D) |
| **GLiNER2.5-Decide** (fastino), English | 1.95 GB | 1.9 GB | CPU, CUDA | 294 ms for one question, 897 ms for three (B, under load); twelve in 0.16-0.21 s with CUDA, 2.0-2.6 s on the CPU (D) |
| **Clef** (Cloudflare): Qwen3.8-27B with a decision head, it also chats | 55 GB, 52 GB after conversion | 19 GB in int4 to 55 GB in f16 | CPU | 20.4 s per request in int8 (A) |

مشخصات دستگاه‌ها:
**A** رایانه رومیزی Ryzen 7 PRO 8700GE (با 8 هسته، 61-64 GB حافظه DDR5، NVMe و GPU یکپارچه Radeon 780M)؛
**B** لپ‌تاپ i7-1355U؛
**C** رایانه Threadripper 3945WX با RTX 3070 هشت‌گیگابایتی که لایه‌های متراکم و لایه‌های DeltaNet روی کارت قرار دارند (مخزن int4 با کوانتش سطری)؛
**D** دستگاه i5-13500 با 62 GB حافظه RAM، کارت RTX PRO 4000 Blackwell SFF با 24 GB حافظه و دو درایو NVMe در آرایه md؛ همان دستگاهی که در [جدول‌های بنچمارک](#benchmarks) استفاده شده است.
هر عدد از صفحهٔ مدل مربوط در [docs/](docs/) یا از [جدول‌های بنچمارک](docs/benchmarks.md) و با تنظیمات دقیق آن گرفته شده است.

هر خانواده صفحه مخصوص خود را دارد: [qwen36.md](docs/qwen36.md) (Qwen3.6، Qwen3-Coder، Qwen3.8-27B، Flint، Muse Spark Open و LFM3-VL)، [mistral-large4.md](docs/mistral-large4.md)، [gguf.md](docs/gguf.md)، [qwen38.md](docs/qwen38.md) (Qwen3.8-Flash-Next و Qwen4-35B-A3B)، [deepseek-v4.md](docs/deepseek-v4.md)، [deepseek-v41.md](docs/deepseek-v41.md)، [mimo.md](docs/mimo.md)، [glm53-flash.md](docs/glm53-flash.md)، [inkling.md](docs/inkling.md)، [kimi_k3.md](docs/kimi_k3.md)، [qwen-image.md](docs/qwen-image.md)، [laya.md](docs/laya.md)، [gliner_decide.md](docs/gliner_decide.md)، [clef.md](docs/clef.md) و GLM-5.2 در [راهنمای شروع سریع](docs/quickstart.md#3-get-the-model).
نقاط بازرسی (checkpoint) دارای معماری مشابه یکی از معماری‌های پشتیبانی‌شده، مانند KAT-Coder v2.5 روی موتور Qwen3.6، بدون تغییر اجرا می‌شوند.

## GPUها

### بدون نیاز به GPU

همه موتورها بدون نصب هیچ چیز دیگری روی CPU اجرا می‌شوند. GPU فقط محل سریع‌تری برای نگهداری وزن‌هاست و الزام نیست: در مدل‌های بزرگ، دیسک سرعت را تعیین می‌کند و در مدل‌های کوچک، RAM.

### Vulkan: هر نوع GPU

هر موتور MoE می‌تواند با درایور Vulkan 1.2 از هر GPU (AMD، Intel، NVIDIA، یکپارچه یا مجزا) به دو روش استفاده کند:

- **لایه متخصص‌ها (expert tier):** حافظهٔ نهان از متخصص‌های مسیریابی‌شده در حافظه GPU که هنگام شروع، بر اساس متخصص‌های استفاده‌شده در گفت‌وگوهای قبلی پر می‌شود و هنگام گفت‌وگو با شما تطبیق می‌یابد. GPU متخصص‌هایی را که در اختیار دارد محاسبه می‌کند و CPU بقیه را؛
- **زنجیره متراکم (dense chain):** یک لایه کامل به‌صورت یک ارسال واحد به GPU ثبت می‌شود و وضعیت جاری مدل از یک لایه تا لایه بعد روی GPU می‌ماند.

اندازه‌گیری‌ها روی GPU یکپارچه Radeon 780M دستگاه A انجام شده‌اند؛ فایل‌های مدل پیش از هر اجرا از page cache خارج شده‌اند و 100 توکن رمزگشایی شده است ([vulkan.md](docs/vulkan.md#the-chain-on-a-radeon-780m)):

| | CPU | Vulkan, expert tier | Vulkan, tier and dense chain |
|---|---|---|---|
| Qwen3.6-35B-A3B, decode | 6.0 tok/s | 8.0 tok/s | **9.9 tok/s** |
| Qwen3.6-35B-A3B, a 512-token prompt | 35.7 s | 12.2 s | **9.5 s** |
| Qwen3.8-Flash-Next (int4 experts), decode | 3.5 tok/s | **3.8 tok/s** | 3.2 tok/s |
| Qwen3.8-Flash-Next, a 512-token prompt | 43.6 s | 38.7 s | **30.1 s** |
| OLMoE, decode (warm) | **23.1 tok/s** | 12.8 tok/s | 17.3 tok/s |

GPU یکپارچه از RAM مشترک با CPU استفاده می‌کند. مزیت آن کاهش محاسبات و خواندن از دیسک برای متخصص‌هایی است که در اختیار دارد؛ بنابراین برای مدلی مانند Qwen3.6 سودمند است، اما ممکن است مدل کوچکی مانند OLMoE که متخصص‌هایش از قبل در RAM قرار دارند، کندتر شود. به همین دلیل راه‌اندازی، Vulkan را برای GPU یکپارچه فقط در Qwen3.6، Qwen3-Coder و Qwen3.8-Flash-Next فعال می‌کند و هر موتور خودش تصمیم می‌گیرد زنجیره متراکم را نیز روی آن اجرا کند یا نه (Qwen3.6 بله، Qwen3.8 خیر). گزینه `--backend vulkan` در هر صورت Vulkan را درخواست می‌کند.

**فعال یا غیرفعال‌کردن GPU.** فرمان `coli setup --backend vulkan` برای هر مدلی از GPU استفاده می‌کند و فرمان `coli setup --backend cpu` (یا `--no-gpu`) همه چیز را روی CPU نگه می‌دارد. موتوری که با Vulkan ساخته شده، فقط زمانی از GPU استفاده می‌کند که متغیر محیطی `COLI_VULKAN=1` هنگام اجرای `coli chat`، `serve` یا `web` تنظیم شده باشد (راه‌اندازی در صورت انتخاب Vulkan این متغیر را تنظیم می‌کند)؛ در غیر این صورت موتور روی CPU اجرا می‌شود. با فعال‌بودن GPU، تنظیم `COLI_VK_CHAIN=0` لایه متخصص‌ها را فعال نگه می‌دارد، اما لایه‌های متراکم را روی CPU اجرا می‌کند. در GPU یکپارچه هر دو حالت را امتحان کنید: روی لپ‌تاپی با Intel Iris Xe (Core i7-1355U)، سرعت رمزگشایی Qwen3.6 روی CPU برابر 2.1 tok/s، با Vulkan برابر 1.7 تا 1.9 و با غیرفعال‌کردن زنجیره متراکم برابر 2.1 بود.

در GPU مجزا، راه‌اندازی Vulkan را برای همه موتورها می‌سازد (در صورت وجود مسیر CUDA و نصب بودن toolkit، ابتدا CUDA انتخاب می‌شود) و لایه‌های متراکم را روی کارت قرار می‌دهد. این همان حالتی است که طراحی برای آن انجام شده است. روی RTX PRO 4000 با 24 GB حافظه (دستگاه D)، سرعت رمزگشایی Qwen3.6-35B-A3B برابر 92.9 tok/s و سرعت خواندن prompt برابر 2,076 tok/s است؛ OLMoE نیز به 299.4 tok/s و 6,867 tok/s می‌رسد ([جدول](#three-backends-on-one-machine)). اگر مدل از ظرفیت کارت بزرگ‌تر باشد، متخصص‌هایی که روی کارت جا نمی‌شوند در یک مخزن میزبان در RAM نگهداری می‌شوند و در هر گام CPU آن‌ها را محاسبه می‌کند و کارت متخصص‌های خودش را هم‌زمان و در همان مرحله محاسبه می‌کند: سرعت رمزگشایی Qwen3.8-Flash-Next IQ2_XS با حجم 68 GB در این حالت 50.6 tok/s است ([vulkan.md](docs/vulkan.md#the-routed-experts-in-the-frame-vk_dmoeh)). یک کاربر سرعت 17 تا 19 tok/s را برای Qwen3.6 روی Tesla V100 با 16 GB گزارش کرده است ([#1852](https://github.com/JustVugg/colibri/issues/1852)). از نتایج کارت گرافیک خودتان استقبال می‌کنیم.

**کارت‌های بدون Resizable BAR** اکنون پشتیبانی می‌شوند. چنین کارتی (همه کارت‌های Turing، کارت‌های Ampere با firmware زمان عرضه و کارت‌های قدیمی AMD با گزینهٔ غیرفعال) اجازه می‌دهد CPU فقط حدود 256 MB از حافظه آن را مستقیم بنویسد؛ نرم‌افزار colibri اکنون وزن‌ها را با استفاده از یک بافر واسط، خودش کپی می‌کند. این مسیر با اجبار به استفاده از آن و شبیه‌سازی پنجره کوچک روی سه دستگاه آزمایش شده و روی 780M هزینه قابل‌اندازه‌گیری ندارد؛ اما هنوز روی کارتی بدون Resizable BAR اندازه‌گیری نشده است ([vulkan.md](docs/vulkan.md#memory-placement-without-resizable-bar)).

CI مسیر Vulkan هر موتور را با توکن‌های CPU و روی یک درایور نرم‌افزاری بررسی می‌کند. GPU اعداد را با ترتیب متفاوتی جمع می‌کند و برخی activationها را در f32 نگه می‌دارد، در حالی که CPU آن‌ها را گرد می‌کند؛ بنابراین پاسخ طولانی ممکن است در حد یک واژه با پاسخ CPU تفاوت داشته باشد ([vulkan.md](docs/vulkan.md#the-other-engines)).

### CUDA: کارت‌های NVIDIA

اگر CUDA toolkit نصب باشد، راه‌اندازی در Linux برای موتورهایی که مسیر CUDA دارند نسخه CUDA را می‌سازد: GLM-5.2/5.3 و Mistral-Large-4، GLM-5.3-Flash، Inkling، Kimi K3، DeepSeek V4 Flash، DeepSeek V4.1 Flash، MiMo-V2.6، Qwen3.8-Flash-Next، Qwen3.6 و مدل‌های قابل‌اجرای آن، OLMoE و موتورهای تصمیم‌گیری (Laya و GLiNER2.5-Decide). در Windows موتور CUDA یک DLL جداگانه است ([windows.md](docs/windows.md)) و در هر انتشار به‌صورت از پیش ساخته‌شده ارائه می‌شود: فایل `colibri-<version>-windows-x86_64-cuda.zip` شامل `coli_cuda.dll` (برای کارت‌هایی با compute capability 8.0 و جدیدتر) و موتورهای colibri، glm53، qwen36، qwen38، kimi_k3، deepseek_v41، mimo، inkling، olmoe، laya و gliner_decide است که آن را بارگذاری می‌کنند؛ DLLهای CUDA مخصوص DeepSeek V4 نیز در آن قرار دارند. فایل را روی آرشیو اصلی استخراج کنید تا راه‌اندازی CUDA را انتخاب کند.

- **اجرای همه لایه‌ها روی کارت** برای Qwen3.6، Qwen3.8 و OLMoE: لایه‌های متراکم، attention و متخصص‌های مسیریابی‌شده‌ای که روی کارت جا می‌شوند در قالب یک زنجیره اجرا می‌شوند و متخصص‌های باقی‌مانده روی CPU اجرا می‌شوند. روی RTX PRO 4000، مدل Qwen3.6-35B-A3B UD-Q4_K_M با سرعت 104.8 tok/s رمزگشایی می‌کند و prompt را با سرعت 3,491 tok/s می‌خواند؛ OLMoE نیز به 354.6 tok/s و 10,418 tok/s می‌رسد ([جدول](#three-backends-on-one-machine)).
- **اجرای DeepSeek V4 Flash، MiMo-V2.6 و Qwen-Image روی زنجیره نیز**؛ در این حالت میزبان فقط متخصص‌های مسیریابی‌شده‌ای را اجرا می‌کند که روی کارت جا نشده‌اند. روی همان کارت: DeepSeek V4 Flash UD-IQ1_S پس از پاسخ نخست، prompt هزارتوکنی را با سرعت 54.6-59.2 tok/s می‌خواند و پاسخ چهارم را با سرعت 11.1-11.3 tok/s رمزگشایی می‌کند (بدون زنجیره به‌ترتیب 27.4-28.0 و 7.0)؛ MiMo-V2.6-Flash Q2_K_S یک prompt با 2,832 توکن را به‌جای 296.5 ثانیه در 86.9 ثانیه می‌خواند؛ Qwen-Image-2.1 Turbo تصویری با وضوح 1024x1024 را در 8 گام و 23.7 ثانیه تولید می‌کند، در برابر 46.6 ثانیه با Vulkan ([cuda.md](docs/cuda.md)).
- **لایه متخصص‌های مسیریابی‌شده روی کارت برای همه موتورها** (`cu_tier.h`) و ماتریس‌های متراکم روی کارت برای DeepSeek V4، V4.1، Kimi K3، GLM-5.3 و MiMo (`cu_dense.h`).
- **اجرای بلوک‌های GGUF روی کارت** (`cuda_bd.cuh`): همه انواع بلوک ggml با 32 وزن یا بیشتر، هر ردیف دقیقاً مطابق فایل؛ prompt از مسیر tensor core عبور می‌کند ([gguf.md](docs/gguf.md)).
- **لایه متخصص‌های VRAM** داغ‌ترین متخصص‌ها را بر اساس مسیریابی اندازه‌گیری‌شده روی کارت نگه می‌دارد؛ مواردی که در حافظه نیستند هم‌زمان روی CPU محاسبه می‌شوند. Qwen3.6 روی دو کارت 8 GB (RTX 3070 و Quadro RTX 4000) با سابقه گرم به سرعت 11.3 tok/s رسید ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md))؛ GLM-5.2 روی شش RTX 5090 با همه متخصص‌ها در حافظه به 9.0-9.2 tok/s رسید ([benchmarks.md](docs/benchmarks.md))؛ DeepSeek V4 Flash روی RTX 5080 به 1.5-1.6 tok/s رسید و prompt با 3,324 توکن را در 90 ثانیه خواند ([deepseek-v4.md](docs/deepseek-v4.md)).
- **لایه‌های DeltaNet در Qwen3.6 روی کارت** (`Q36_DN_GPU=1`، اختیاری). هر یک از 30 لایه DeltaNet در Qwen3.6 قبلاً داده‌های خود را برای هر توکن چهار بار بین کارت و CPU کپی می‌کرد؛ اکنون توکن رمزگشایی کل لایه را روی کارت اجرا می‌کند و وضعیت بازگشتی آن در VRAM می‌ماند. روی RTX 3070 با لایه‌های متراکم در VRAM: سرعت 25.4 تا 30.0 tok/s ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md#the-deltanet-layer-on-the-card-q36_dn_gpu1)).
- **کارت‌های قدیمی‌تر.** اگر CUDA toolkit دیگر برای کارت شما کامپایل نکند (CUDA 13 و V100 در [#1852](https://github.com/JustVugg/colibri/issues/1852))، راه‌اندازی پیش از ساخت متوجه می‌شود و با توضیح علت، از کارت از طریق Vulkan استفاده می‌کند؛ نصب CUDA 12.x مسیر CUDA را دوباره فعال می‌کند. لایه CUDA در DeepSeek V4 برای Pascal و Turing نیز ساخته می‌شود (`CUDA_ARCH=portable-pre-ampere NO_TC=1`).

جزئیات کامل: [docs/cuda.md](docs/cuda.md).

### Apple Silicon

یک backend مبتنی بر Metal محاسبات متخصص‌ها را برای چند موتور روی GPU با حافظه یکپارچه انجام می‌دهد ([docs/metal.md](docs/metal.md)). آرشیو macOS در هر انتشار شامل نسخه‌های ساخته‌شده با آن برای `colibri`، `inkling` و `kimi_k3` است: با تنظیم `COLI_METAL=1` (برای Kimi K3 از `K3_METAL=1` استفاده کنید) آن را فعال می‌کنید و در غیر این صورت موتور روی CPU اجرا می‌شود. برای ساخت از کد منبع، از `METAL=1` استفاده کنید؛ راه‌اندازی یک‌مرحله‌ای نسخه CPU را می‌سازد.

<a id="system-one-mode-ask-a-closed-question"></a>

## System One: تصمیم‌گیری همراه با احتمال

بیشتر درخواست‌هایی که افراد از مدل دارند، انتخاب هستند نه نوشتن یک پاراگراف: کدام صف، کدام نتیجه، بله یا خیر. درخواست `POST /v1/systemone` یک وضعیت (متن یا JSON) و پرسش‌هایی با نوع مشخص دریافت می‌کند و برای هر پرسش، احتمال همه گزینه‌های مجاز و میزان اطمینان را برمی‌گرداند. هیچ متنی تولید نمی‌شود؛ بنابراین پاسخ نمی‌تواند خارج از فهرست شما باشد و «مدل مطمئن نیست» به عددی تبدیل می‌شود که می‌توانید برای آن آستانه تعیین کنید.

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "340 lines, 8 files, no tests. CI is green but nothing covers that path.",
  "questions": {
    "review": {"type": "choice", "instructions": "What should the reviewer do?",
               "criteria": {"merge": null, "request changes": null, "close": null}},
    "risky":  {"type": "noul", "instructions": "Is this change risky?"}}}'
```

پاسخ نوع `choice` شامل برچسب انتخاب‌شده، احتمال هر برچسب و مقدار `confidence` از 0 (احتمال‌های هم‌سطح) تا 1 (اطمینان کامل) است؛ نوع `noul` احتمال پاسخ بله و نوع `score` سطح مورد انتظار را برمی‌گرداند.

چه کسی پاسخ می‌دهد؟

- **هر مدل گفت‌وگویی که colibri اجرا می‌کند**، از طریق امتیازدهی: به‌جای نوشتن پاسخ، احتمال هر گزینه را محاسبه می‌کند. برای چند پرسش درباره یک سند، سند فقط یک بار خوانده می‌شود: در Qwen3.6، پاسخ به چهار پرسش درباره یک سند روی همان رایانه CPU، 5.7 برابر سریع‌تر از تولید همان پاسخ‌ها بود.
- **سه مدل تصمیم‌گیری اختصاصی** که در یک گذر روبه‌جلو و با کالیبراسیونی که سازندگانشان تنظیم کرده‌اند کار می‌کنند: [Laya](docs/laya.md) (Convai Innovations)، [GLiNER2.5-Decide](docs/gliner_decide.md) (fastino) و [Clef](docs/clef.md) (Cloudflare؛ این مدل گفت‌وگو هم می‌کند). اندازه و سرعت آن‌ها در [جدول مدل‌های تصمیم‌گیری](#which-model-for-my-machine) آمده است.

**مهاجرت از Jev.** درخواست و پاسخ همان قالب API سرویس Jev از TypeSafe را دارند؛ بنابراین یک کلاینت Jev با تغییر نشانی پایه و بدون تغییر دیگری به colibri متصل می‌شود: `TYPESAFE_BASE_URL=http://127.0.0.1:8000` (کلیدی که از قبل ارسال می‌کند پذیرفته می‌شود، اگر سرور بدون `COLI_API_KEY` اجرا شده باشد). دو SDK رسمی، بدون تغییر، در برابر `coli serve` آزمایش شده‌اند.

همین حالت در ترمینال (با دستور `/decide merge | request changes | close` در `coli chat`) و در صفحه System One رابط گفت‌وگو نیز وجود دارد. شرح کامل درخواست و پاسخ، قواعد امتیازدهی و مواردی که این قابلیت در آن‌ها مفید نیست: [docs/systemone.md](docs/systemone.md).

## گفت‌وگو در مرورگر

فرمان `coli web` مدل و رابط گفت‌وگو را اجرا می‌کند و صفحه گفت‌وگو را در مرورگر باز می‌کند؛ درست مانند راه‌اندازی یک‌مرحله‌ای. فرمان `coli ui` همان رابط گفت‌وگو را در کنار یک نمونه در حال اجرای `coli serve` باز می‌کند؛ چه روی همین رایانه و چه روی رایانه‌ای دیگر. استدلال مدل در بخشی جداگانه، فرمول‌های نوشته‌شده با LaTeX به‌شکل ریاضی، تصویر برای مدل‌های دارای بخش بینایی (و ویرایش تصویر با Qwen-Image)، خواندن اسناد (PDF، Word، OpenDocument، PowerPoint، صفحات وب و متن) و افزودن آن‌ها به پیام، جست‌وجوی وب، نقشه متخصص‌ها، نمایشگر زنده، System One، صفحه مدل‌ها و عامل‌های کدنویسی که از پیش برای اتصال به colibri تنظیم شده‌اند، از قابلیت‌های آن هستند. رابط از هفت زبان و دو پوسته روشن و تاریک پشتیبانی می‌کند. راهنما: [ui/README.md](ui/README.md).

![رابط گفت‌وگو: یک پرسش، استدلال جمع‌شده، پاسخ و سرعت آن](docs/media/ui/ui-chat.png)

*مدل LFM3-VL-2B روی CPU دستگاه i5-13500 با سرعت 32 tok/s.*

![نمایشگر: وضعیت مدل، سرعت، توکن‌های نوشته‌شده، prompt، پردازنده و RAM موتور](docs/media/ui/ui-monitor.png)

*نمایشگر هنگام پاسخ‌گویی LFM3-VL-2B: سرعت 31.6 tok/s، خواندن prompt در 0.1 ثانیه و مصرف 2.1 GB از RAM.*

![گفت‌وگو با نقشه متخصص‌ها: یک خانه برای هر متخصص در هر یک از 16 بلوک OLMoE](docs/media/ui/ui-experts.png)

*OLMoE با نقشه متخصص‌ها در کنار گفت‌وگو: هر خانه نماینده یک متخصص در هر بلوک است؛ خانه سفید یعنی متخصص در این گام انتخاب شده و خانه کهربایی یعنی در همین پاسخ استفاده شده است.*

![صفحه System One: یک درخواست pull request فقط یک بار خوانده می‌شود و احتمال هر پاسخ مجاز و میزان اطمینان مدل نمایش داده می‌شود](docs/media/ui/ui-systemone.png)

*System One: سند و تنها پاسخ‌هایی را که مدل اجازه انتخاب آن‌ها را دارد، به آن بدهید. در این نمونه، Qwen3.6-35B روی RTX PRO 4000 یک pull request را می‌خواند که محدودیت اندازه حافظه نهان را نقض می‌کند: گزینه «درخواست تغییر» با احتمال **81٪**، آنتروپی 0.56 (عدم اطمینان)، 98 توکن خوانده‌شده و صفر توکن تولیدشده.*

**پروفایل‌سازی (profiling)** نمایشگر مشخص می‌کند هر مرحله از هر نوبت، به تفکیک فاز، چقدر زمان صرف کرده است (انتظار برای متخصص‌ها، محاسبات ماتریسی آن‌ها، attention و سرِ LM) و این اطلاعات را برای نوبت‌های متوالی نشان می‌دهد.

### رابط ترمینال

فرمان `coli tui` همان گفت‌وگو را در ترمینال اجرا می‌کند؛ در یک فایل C و بدون کتابخانه جانبی: گفت‌وگوها، پاسخ جریانی با استدلال جمع‌شده، نمایشگر (`F2`) با اطلاعات CPU و RAM موتور، GPU و VRAM آن و پروفایل هر نوبت، نقشه متخصص‌ها (`ctrl+e`) و مرغ مگس‌خوار صفحه گفت‌وگو که به‌شکل تصویر در ترمینال‌های دارای پشتیبانی sixel رسم می‌شود (Windows Terminal، foot و WezTerm). این رابط به یک نمونه در حال اجرای `coli serve` متصل می‌شود یا با گزینه `--model` خودش آن را راه می‌اندازد. راهنما: [docs/tui.md](docs/tui.md). فرمان `coli chat` همچنان رابط گفت‌وگوی کلاسیک خط‌به‌خط است و اسکریپت‌ها و pipeها نیز می‌توانند با آن کار کنند.

![رابط ترمینال: گفت‌وگوها، پرسش، استدلال جمع‌شده، پاسخ، سرعت و مرغ مگس‌خوار در کادر ورودی](docs/media/tui/tui-chat.png)

*Qwen3.8-Flash-Next روی RTX PRO 4000 از طریق `coli serve` و با زمینه 64K.*

## استفاده از colibri در برنامه‌های دیگر

فرمان `coli serve` (که راه‌اندازی آن را برای شما اجرا می‌کند) یک سرور با چند API است:

- **سازگار با OpenAI:** مسیرهای `/v1/chat/completions`، `/v1/completions` و `/v1/models`، همراه با پاسخ جریانی، پاسخ‌های JSON، دنباله‌های توقف و logprobs؛
- **سازگار با Anthropic:** مسیر `/v1/messages`؛ بنابراین Claude Code و SDKهای Anthropic نیز با آن کار می‌کنند؛
- **فراخوانی ابزارها (tool calling)** در همه موتورهای گفت‌وگو به‌جز Inkling و OLMoE، با قالب بومی هر مدل ([جدول پشتیبانی هر موتور](docs/api.md#tool-calling-support))؛
- **ورودی تصویر** در GLM-5.3-Flash، DeepSeek V4.1 Flash، MiMo-V2.6، Qwen3.8-Flash-Next، Qwen3.8-27B، LFM3-VL و Mistral-Large-4 (از فایل GGUF و با فایل `mmproj` در کنار آن): با درج مسیر در پیام `coli chat`، پیوست در `coli web` یا `coli ui` یا بخش `image_url`؛
- **ورودی سند** در همه موتورهای گفت‌وگو: دستور `/file PATH` در `coli chat` (یا اجرای `coli chat --file PATH`) متن یک فایل متنی یا PDF را همراه پیام بعدی ارسال می‌کند. فقط فایلی خوانده می‌شود که به این شکل مشخص شده باشد؛ هرگز مسیری که داخل متن پیام آمده باشد خوانده نمی‌شود. فایل باید عادی و دارای پسوند متنی یا `.pdf` باشد، حجم آن حداکثر 64 MiB و طول آن حداکثر 2 میلیون نویسه باشد. PDF در فرایندی جداگانه و با محدودیت زمان و حافظه، به کمک `pdftotext` (از بسته poppler) یا `pypdf` تجزیه می‌شود؛
- **تولید تصویر** با Qwen-Image-2.1 از طریق `POST /v1/images/generations` و ویرایش تصویر با `POST /v1/images/edits`؛ همچنین تصویر در ترمینال با `coli chat` نمایش داده می‌شود ([qwen-image.md](docs/qwen-image.md))؛
- **تصمیم‌گیری** از طریق `POST /v1/systemone` ([بخش بالا](#system-one-a-decision-with-a-probability))؛
- **چند گفت‌وگوی هم‌زمان** در همه موتورهای متنی: فرمان `coli serve --kv-slots N` حداکثر 16 گفت‌وگو را نگه می‌دارد که هرکدام حافظه نهان جداگانه دارند و توکن بعدی آن‌ها با هم رمزگشایی می‌شود ([api.md](docs/api.md#isolated-kv-contexts)).

ابزارهای خط فرمان کدنویسی و ویرایشگرها مانند هر ارائه‌دهنده سازگار با OpenAI متصل می‌شوند: نشانی پایه `http://127.0.0.1:8000/v1`، شناسه مدلی که `coli status` چاپ می‌کند و هر کلید غیرخالی ([docs/api.md](docs/api.md#connect-a-coding-cli-or-editor)).

## نحوه کار

![مسیر توکن: مسیریابی، اجتماع، جای‌دهی، هم‌پوشانی و یادگیری](docs/media/token-path.png)

هر لایه از هر توکن، همین پنج مرحله را طی می‌کند: مسیریابی، اجتماع، جای‌دهی، هم‌پوشانی و یادگیری. هدف طراحی این است که **جای‌دهی فقط سرعت را تعیین کند**: تصمیم‌های مسیریاب و دقت وزن‌ها، چه متخصص از VRAM پاسخ دهد، چه از RAM و چه از دیسک، یکسان باقی بمانند.

![VRAM، RAM و NVMe به‌عنوان سه سطح نگهداری متخصص‌ها](docs/media/tiers.png)

- **کامپایل JIT برای وزن‌ها.** یک کامپایلر JIT هرگز کل برنامه را کامپایل نمی‌کند؛ رفتار برنامه را زیر نظر می‌گیرد و مسیرهای پرتکرار را کامپایل می‌کند. نرم‌افزار colibri همین ایده را برای وزن‌ها به کار می‌برد. میزان استفاده اندازه‌گیری‌شده از متخصص‌ها تعیین می‌کند کدام متخصص در VRAM، RAM یا دیسک قرار بگیرد: یک حافظه نهان LRU برای هر لایه، به‌علاوه مجموعه‌ای از متخصص‌های داغ که از گفت‌وگوهای خودتان یاد گرفته می‌شوند (`.coli_usage` که در هر نوبت به‌روزرسانی می‌شود). هرچه بیشتر از colibri استفاده کنید، سریع‌تر می‌شود. این روش به این دلیل کار می‌کند که مسیریابی ساختار قابل‌اندازه‌گیری دارد ([نقشه متخصص‌ها](https://github.com/JustVugg/colibri/issues/175)).
- **برای خواندن دیسک دوبار منتظر نمانید.** سه ماتریس هر متخصص با یک فراخوانی `pread` خوانده می‌شوند؛ مجموعه‌ای از بارگذارها، متخصص‌های غایب را هم‌زمان با محاسبه متخصص‌های حاضر می‌خوانند؛ یک دسته از موقعیت‌ها هر متخصص را فقط یک بار می‌خواند؛ و یک رشته نگاه‌به‌جلوی مسیریاب می‌تواند متخصص‌های لایه بعد را پیش‌بارگذاری کند (مسیریابی GLM-5.2 در یک لایه جلوتر 71.6٪ قابل پیش‌بینی است). گزینه `DIRECT=1` (یعنی O_DIRECT) در درایوهای NVMe سریع اغلب بهبود بزرگی ایجاد می‌کند و در درایوهای دیگر ممکن است بی‌اثر یا حتی بدتر باشد؛ روی دستگاه خودتان اندازه‌گیری کنید ([tuning.md](docs/tuning.md)).
- **بیش از یک SSD.** فرمان `COLI_MODEL_MIRROR=/second/glm52_i4 ./coli chat --model /fast/glm52_i4` مدل را از نسخه‌ای روی درایو دوم می‌خواند. دو درایو NVMe با کنترلرهای مستقل، افزایش 37.5% در سرعت رمزگشایی نشان داده‌اند؛ آینه‌سازی ناقص روی یک درایو کوچک‌تر نیز کار می‌کند ([multidisk.md](docs/multidisk.md)).
- **از لپ‌تاپ تا رک سرور.** در لپ‌تاپ 25 GB همه متخصص‌ها از دیسک خوانده می‌شوند؛ کند اما درست. در یک میزبان بزرگ، همه متخصص‌ها در حافظه می‌مانند (`CUDA_EXPERT_GB=auto PIN_GB=all`) و دیسک از فرایند رمزگشایی کنار می‌رود. گزینه `COLI_NUMA=1` وزن‌های مقیم را میان کنترلرهای حافظه یک میزبان چندسوکت توزیع می‌کند و حالت خوشه‌ای محلی، متخصص‌های مسیریابی‌شده را روی رایانه‌های دیگر اجرا می‌کند ([cluster.md](docs/cluster.md)).
- **مدلی وفادار به مرجع.** هر موتور در CI با پیاده‌سازی مرجع مدل خود و روی یک نمونه آزمایشی کوچک بررسی می‌شود. attention از نوع MLA در GLM-5.2 وضعیت KV فشرده‌ای نگه می‌دارد (576 عدد اعشاری برای هر توکن به‌جای 32,768؛ یعنی 57 برابر کوچک‌تر) که پس از راه‌اندازی مجدد نیز باقی می‌ماند؛ بنابراین گفت‌وگو دوباره باز می‌شود، بدون اینکه لازم باشد prompt از نو خوانده شود.
- **رمزگشایی حدسی که ارزش هزینه‌اش را دارد.** سرِ MTP هشت‌بیتی GLM-5.2 در صورت سودمند بودن، به‌طور میانگین 2.2-2.8 توکن را در هر گذر روبه‌جلو پیش‌نویس می‌کند؛ سرِ MTP مدل Qwen3.8-Flash-Next به‌طور پیش‌فرض روشن است و با همان خروجی، 16-20٪ افزایش سرعت می‌دهد؛ prompt lookup نیز در ویرایش کد 6-7٪ کمک می‌کند. سرِ MTP در Qwen3.6 (`Q36_MTP=1`) سرعت رمزگشایی را در CUDA از 99.7-104.5 به 115.8-120.1 tok/s و در Vulkan از 83.2-83.8 به 99.9-109.3 می‌رساند (روی RTX PRO 4000). سرِ DSpark در DeepSeek V4.1 به‌اندازه‌ای که میزان اطمینان اجازه دهد پیش‌نویس تولید می‌کند و یک دروازه، پیش‌نویس‌های غیراقتصادی را کنار می‌گذارد. هرجا هزینه پیش‌نویس از صرفه‌جویی آن بیشتر باشد (DeepSeek V4)، این قابلیت خاموش می‌ماند ([speculative.md](docs/speculative.md)، [tuning.md](docs/tuning.md#speculation-and-reproducibility)).

موتور برای هر خانواده مدل یک فایل C دارد (`c/colibri.c` برای GLM-5.2) که روی headerهای مشترک ساخته شده است؛ بدون BLAS و بدون نیاز به Python در زمان اجرا. Python فقط برای راه‌اندازی، اجراکننده، مبدل‌ها و درگاه API استفاده می‌شود.

<a id="what-it-achieves"></a>

## بنچمارک‌ها

![سرعت رمزگشایی اندازه‌گیری‌شده GLM-5.2 بر اساس رده سخت‌افزار](docs/media/ladder.png)

همان موتور و همان مخزن int4؛ سخت‌افزار فقط محل قرارگیری متخصص‌ها را تغییر می‌دهد. سرعت رمزگشایی GLM-5.2 از [جدول‌های کامل](docs/benchmarks.md):

- **6 کارت RTX 5090 و همه متخصص‌ها در حافظه:** 5.8-6.8 tok/s و با interleave انتخابی NUMA برابر 9.0-9.2 ([گزارش آزمایش](docs/experiments/glm52-6x5090-2026-07-12.md))؛
- **128 GB حافظه و فقط CPU** (Ryzen AI Max+ 395): سرعت 1.83 tok/s در حالت گرم ([#200](https://github.com/JustVugg/colibri/issues/200))؛
- **یک رایانه در اندازه کلاس لپ‌تاپ با RTX 5070 Ti:** سرعت 1.07 tok/s ([#273](https://github.com/JustVugg/colibri/issues/273))؛
- **لپ‌تاپی با 25 GB که پروژه از آن شروع شد:** سرعت 0.05-0.1 tok/s در حالت سرد؛ کف عملکرد واقعی.

### سه backend روی یک دستگاه

دستگاه i5-13500 با 62 GB حافظه RAM و RTX PRO 4000 Blackwell SFF (24 GB، توان 70 W)؛ هر مدل از طریق `coli serve` ارائه شده است: یک prompt تازه با 450 توکن و سپس پاسخ جریانی با 128 توکن، با احتساب HTTP درخواست؛ بهترین نتیجه از دو اجرا، بر حسب tok/s.

| GGUF | CUDA prompt | CUDA decode | Vulkan prompt | Vulkan decode | CPU prompt | CPU decode |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_M | 3,491 | 104.8 | 2,076 | 92.9 | 122.6 | 13.9 |
| LFM3-VL-2B Q4_K_M | 12,317 | 235.1 | 8,174 | 214.1 | 286.5 | 34.5 |
| OLMoE-1B-7B-0125-Instruct Q4_K_M | 10,418 | 354.6 | 6,867 | 299.4 | 279.9 | 47.4 |
| LFM3-VL-2B F16 | 11,524 | 103.4 | 7,767 | 99.3 | 49.7 | 6.4 |
| Qwen3.8-Flash-Next IQ2_XS (68 GB: the experts the card cannot hold stay in RAM) | 217.1 | 51.4 | 214.3 | 50.6 | 38.3 | 9.3 |

### مدل‌های بزرگ روی همان دستگاه

دوباره دستگاه D؛ هر مدل از GGUF منتشرشده خود و از طریق `coli serve` اجرا شده است. داده‌هایی که نه در کارت و نه در RAM جا می‌شوند، از دو درایو NVMe خوانده می‌شوند. توکن در ثانیه، مطابق صفحهٔ هر مدل:

| GGUF | size | backend | prompt | decode |
|---|---:|---|---:|---:|
| Inkling-Small UD-IQ2_XXS | 77 GB | Vulkan | 15.1-33.1 | 10.92-11.53 ([vulkan.md](docs/vulkan.md)) |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | CUDA | 478-492 | 41.5 † |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | Vulkan | 276 | 33.0-33.4 † |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | CUDA | 2,832 tokens in 86.9 s | 5.4-8.7 ([cuda.md](docs/cuda.md#mimo-v26-on-cuda-every-layer-on-the-cuda-chain-mimo_cuchainh)) |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | Vulkan | 8.2 | 7.8 ([gguf.md](docs/gguf.md)) |
| DeepSeek V4 Flash 0731 UD-IQ2_XXS | 85 GB | Vulkan | 19.7-20.4 | 6.18-6.25 ([vulkan.md](docs/vulkan.md)) |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | CUDA | 54.6-59.2 | 9.4-11.3 ‡ |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | Vulkan | 21.1-21.3 | 6.6-7.1 ‡ |
| DeepSeek V4.1 Flash UD-IQ1_S | | Vulkan | 31.8 over 3,403 tokens | 5.01-5.29 ([deepseek-v41.md](docs/deepseek-v41.md)) |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | CUDA | 17.1-17.5 | 5.2 † |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | Vulkan | 20.9-23.4 | 5.2-6.0 ‡ |
| Muse Spark Open UD-IQ1_S | 176 GB | Vulkan | 5.0-5.3 | 1.55-1.58 ([qwen36.md](docs/qwen36.md#muse-spark-open)) |
| Mistral-Large-4 UD-IQ1_S | 233 GB | CUDA | 240 tokens in 66-82 s | 1.34-1.36 ([mistral-large4.md](docs/mistral-large4.md)) |
| GLM-5.2 UD-IQ1_S | 202 GB | Vulkan | | 0.633-0.658 ([gguf.md](docs/gguf.md)) |
| Kimi K3 UD-IQ1_S | 594 GB | Vulkan | 31 tokens in 46.5 s | 0.349 ([gguf.md](docs/gguf.md)) |

† برای نسخه 2.2.0 روی دستگاه D اندازه‌گیری شده است: prompt با 1000 توکن و سپس رمزگشایی 300 توکن.
‡ برای نسخه 2.3.0 روی دستگاه D و به همان روش اندازه‌گیری شده است؛ چهار پاسخ در هر سرور: prompt پس از پاسخ اول و رمزگشایی پاسخ‌های بعدی.

### زمینه‌های طولانی و عامل‌ها

- **زمینه 256k با سرعت زمینه 64k.** Qwen3.8-Flash-Next IQ2_XS روی زنجیره CUDA دستگاه D و با زمینه 262,144 توکن: سرعت prompt از 15.6 به 151 tok/s و سرعت رمزگشایی از 9.6 به 42.9 tok/s می‌رسند (طرح RAM با یک بخش prompt و K/V در قالب float16 روی کارت؛ در 65,536 توکن، prompt با سرعت 208 tok/s و رمزگشایی با سرعت 52.2 tok/s؛ در 131,072 توکن به‌ترتیب 190 tok/s و 51.9 tok/s) ([qwen38.md](docs/qwen38.md)).
- **نوبت‌های عامل فقط داده‌های جدید را می‌خوانند.** یک درخواست کوتاه میان دو نوبت (مثلاً عامل از عنوان گفت‌وگو می‌پرسد) به‌جای دریافت وضعیت گفت‌وگو، آن را موقتاً کنار می‌گذارد؛ این قابلیت در همه موتورها وجود دارد (`COLI_PARK`). نوبت دوم Hermes Agent روی Qwen3.8-Flash-Next با 14,810 توکن: زمان از 86 ثانیه به 4.9 ثانیه کاهش یافت ([qwen38.md](docs/qwen38.md#an-agents-turns)).
- **حافظه‌های نهان KV در قالب float16:** مدل GLM-5.3 در زمینه 131,072 توکن، 11.9 GB به‌جای 23.9 GB اشغال می‌کند ([CHANGELOG](CHANGELOG.md)).

کیفیت اندازه‌گیری می‌شود و فرض گرفته نمی‌شود: هزینه مخزن int4 و آزمایش‌های حذف کوانتش در [benchmarks.md](docs/benchmarks.md#quality-benchmark) آمده است. برای افزودن دستگاه خود، [روش بنچمارک‌گیری](docs/benchmarking.md) را دنبال کنید و مسئله‌ای همراه با اعداد ثبت کنید.

## نصب دستی

<a id="1-get-colibri"></a>

**1. برنامه.** آرشیو متناسب با سیستم‌عامل خود را از [صفحه انتشارها](https://github.com/JustVugg/colibri/releases) دریافت کنید (Linux با معماری x86_64 و aarch64، macOS و Windows؛ بدون نیاز به کامپایلر و فقط با نیاز به [Python 3](https://www.python.org/downloads/) برای اجراکننده و API)، آن را از حالت فشرده خارج کنید و سپس `python3 coli info` را اجرا کنید. موتورهای Linux و Windows دارای Vulkan داخلی و پوشه `shaders/` در کنار خود هستند و نسخه‌های macOS از Metal استفاده می‌کنند؛ برای کارت NVIDIA در Windows، آرشیو CUDA را نیز اضافه کنید. آرشیو aarch64 (برای Raspberry Pi 4 یا 5، Graviton و Ampere) از نوع ساده armv8-a است و روی CPU اجرا می‌شود؛ هسته‌ای که دستورهای dot-product داشته باشد با موتوری که برای آن ساخته شده سریع‌تر است ([quickstart](docs/quickstart.md)). همچنین می‌توانید از کد منبع و با `gcc` (یا clang) و OpenMP بسازید؛ در FreeBSD x86-64، فرمان `gmake` با clang و OpenMP موجود در سیستم پایه می‌سازد:

```bash
git clone https://github.com/JustVugg/colibri && cd colibri/c
./setup.sh                                # بررسی gcc/OpenMP، ساخت و خودآزمایی
make qwen36 VK=1                          # ساخت یک موتور؛ در اینجا با Vulkan (برای CUDA از CUDA=1 استفاده کنید)
```

<a id="2-get-the-model"></a>

**2. یک مدل.** هر یک از مدل‌های جدول‌های [بالا](#which-model-for-my-machine) قابل استفاده‌اند: شناسه‌های راه‌اندازی به مخازن Hugging Face نگاشت می‌شوند و صفحه هر مدل فرمان دانلود و تبدیل را دارد. برای GLM-5.2 از مخزن گروه‌مقیاس‌شده (gs64) همراه با سرِ MTP هشت‌بیتی استفاده کنید: [`mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp`](https://huggingface.co/mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp) با حجم 429 GB؛ یا برای GLM-5.3 از [`Justvugg/GLM-5.3-colibri-int4-g64`](https://huggingface.co/Justvugg/GLM-5.3-colibri-int4-g64) با حجم 419 GB و بدون سرِ MTP استفاده کنید. از mirrorهای قدیمی‌تر int4 سطری استفاده نکنید: کیفیت آن‌ها حدود 9 امتیاز پایین‌تر اندازه‌گیری شده و باعث پاسخ‌های تکراری مسئله [#455](https://github.com/JustVugg/colibri/issues/455) شده‌اند. فرمان `./coli convert --model /nvme/glm52_i4` همان مخزن را از انتشار FP8 به‌صورت قطعه‌به‌قطعه می‌سازد، بدون آنکه لازم باشد کل 756 GB هم‌زمان روی دیسک موجود باشد. روش بررسی سرِ MTP و بقیه موارد: [quickstart.md](docs/quickstart.md#3-get-the-model). فایل GGUF موجود نیازی به تبدیل ندارد: نخستین فایل آن را با `./coli import` وارد کنید ([بخش بالا](#from-a-gguf)).

<a id="3-run-it"></a>

**3. اجرا.** این فرمان‌ها را از پوشه `c/` در نسخه دریافت‌شده از کد منبع یا از پوشهٔ نسخهٔ استخراج‌شده اجرا کنید. اجراکننده فایل `config.json` مدل را می‌خواند و موتور و الگوی گفت‌وگوی آن را انتخاب می‌کند؛ بنابراین فرمان‌ها برای همه مدل‌ها یکسان‌اند:

```bash
./coli chat  --model /nvme/qwen36          # گفت‌وگوی کلاسیک در ترمینال، خط‌به‌خط (همچنین برای اسکریپت‌ها و pipeها)
./coli web   --model /nvme/qwen36          # API به‌همراه رابط گفت‌وگو؛ مرورگر را باز می‌کند
./coli serve --model /nvme/qwen36          # فقط API
./coli plan  --model /nvme/qwen36          # محل قرارگیری مدل: VRAM، RAM و دیسک
./coli doctor --model /nvme/qwen36         # بررسی فقط‌خواندنی: آیا همه‌چیز آماده است؟
./coli tune  --model /nvme/qwen36          # اندازه‌گیری و ذخیره سریع‌ترین تنظیمات امن این دستگاه
./coli import /nvme/Flint-UD-Q4_K_XL.gguf  # فایل GGUF؛ فایل Flint-UD-Q4_K_XL.colibri را در کنار آن می‌سازد
./coli ui                                  # فقط رابط گفت‌وگو، در کنار coli serve در حال اجرا
./coli tui                                 # گفت‌وگوی تمام‌صفحه در ترمینال، همراه نمایشگر و نقشه متخصص‌ها (روی coli serve در حال اجرا یا همراه --model)
```

در Windows آرشیو انتشار شامل `coli.cmd` است (`coli.cmd chat --model D:\qwen36`)؛ در نسخه دریافت‌شده از کد منبع از `py -3 c\coli` استفاده کنید. فایل‌های `.exe` موتور هستند، نه اجراکننده. همه گزینه‌ها و متغیرها: [SETTINGS.md](docs/SETTINGS.md) و [ENVIRONMENT.md](docs/ENVIRONMENT.md).

## پژوهش و روش کمک به پروژه

هدف colibri این است که مدل‌های پیشرفته کمتر به سخت‌افزار کمیاب وابسته باشند و هزینه اجرای آن‌ها کاهش یابد. برای این کار باید روش ذخیره‌سازی و جابه‌جایی وزن‌ها را تغییر داد، تعیین کرد چه چیزی در VRAM، RAM یا فضای ذخیره‌سازی قرار بگیرد، کار CPU و GPU را هم‌پوشانی کرد و روش‌های تازه رمزگشایی را آزمود. هیچ چیزی صرفاً به دلیل رایج بودن حفظ نمی‌شود و هیچ روشی فقط به این دلیل پذیرفته نمی‌شود که در یک بنچمارک کوچک سریع به نظر می‌رسد؛ معیار نهایی، استنتاج سرتاسری روی دستگاه‌های واقعی است، همراه با اندازه‌گیری کیفیت در کنار سرعت. پرسش‌های باز پروژه:

| فرضیه | شواهد موجود | آزمایش‌های موردنیاز |
|---|---|---|
| سابقه مسیریابی می‌تواند محل قرارگیری متخصص‌ها را بهتر از روش ساده LRU تعیین کند | جای‌گذاری‌های یادگرفته‌شده عملکرد بارهای کاری تکراری را بهبود می‌دهند، اما ممکن است بیش از حد با یک prompt خاص سازگار شوند. | این نتیجه باید با آزمون‌های A/B روی داده‌های کنارگذاشته‌شده و در نشست‌های مستقل، برای بارهای کاری کدنویسی، گفت‌وگو، چندزبانه و متن‌های طولانی بررسی شود. |
| چند SSD می‌توانند پهنای باند مستقل را به سرعت رمزگشایی تبدیل کنند | اندازه‌گیری دو درایو مستقل NVMe، افزایش ۳۷٫۵ درصدی سرعت رمزگشایی را نشان داده است؛ افزودن درایو سومِ کندتر، پس از توزیع وزن‌دار داده‌ها، تأثیر محسوسی نداشته است ([اندازه‌گیری‌ها](docs/multidisk.md#what-has-been-measured)). | این نتیجه باید با سرعت‌های مختلف درایو، چیدمان‌های متفاوت کنترلر و وضعیت‌های گوناگون حافظه نهان تکرار شود. |
| یک برنامه‌ریز آگاه از سخت‌افزار می‌تواند به‌طور خودکار به پیکربندی بهینه هر دستگاه نزدیک شود | در حال حاضر، ظرفیت‌های RAM و VRAM و چندین backend شناسایی می‌شوند و فرایند راه‌اندازی، نوع ساخت موتور را انتخاب می‌کند. | طرح تولیدشده باید با جست‌وجوی کنترل‌شده پارامترها در لپ‌تاپ‌ها، ایستگاه‌های کاری، میزبان‌های NUMA و سامانه‌های چند GPU مقایسه شود. |
| نمایش‌های بدون اتلاف یا با کیفیت محدودشده می‌توانند جابه‌جایی وزن‌ها را به‌اندازه‌ای کاهش دهند که مؤثر باشد | آزمایش‌های مقایسه‌ای برای قالب‌ها و روش‌های کوانتیزه‌سازی، همراه با معیارهای کنترل صحت و کیفیت، وجود دارند. | کیفیت، حجم داده جابه‌جاشده، تأخیر و هزینه هر توکن مفید باید هم‌زمان دوباره اندازه‌گیری شوند؛ نسبت فشرده‌سازی به‌تنهایی کافی نیست. |
| حدس‌زنی آگاه از مسیریابی می‌تواند پیش از بارگذاری تقریباً کامل متخصص‌ها نیز سودمند باشد | پیش‌نویس‌های MTP و مبتنی بر دستور زبان کار می‌کنند؛ بااین‌حال، برای MTP در نرخ برخورد حدود ۸۵ درصدی متخصص‌ها، افت ۳۲ درصدی نیز اندازه‌گیری شده است. | نقطه سربه‌سر باید بر اساس نرخ پذیرش، نرخ برخورد متخصص‌ها، اجتماع batch و عمق پیش‌نویس مشخص شود. |
| هم‌پوشانی CPU و GPU می‌تواند انتقال داده و همگام‌سازی را پنهان کند، نه اینکه صرفاً گلوگاه را جابه‌جا کند | در CUDA، Metal و Vulkan بهبودهایی مشاهده شده است؛ اما CPUهای سریع، GPUهای یکپارچه و نرخ پایین حضور داده‌ها در حافظه می‌توانند این مزیت را از بین ببرند. | باید برای هر مرحله، پروفایل‌گیری و آزمون‌های A/B با تغییر یک متغیر انجام شود؛ این آزمایش‌ها باید سامانه‌های PCIe، حافظه یکپارچه و بارگذاری کامل در حافظه را پوشش دهند. همچنین آزمایش با کارت‌های مجزای بیشتری در رده و زنجیره Vulkan، فراتر از کارت اندازه‌گیری‌شده (RTX PRO 4000)، لازم است. |

می‌خواهید کمک کنید؟ یکی از ردیف‌ها را انتخاب کنید و نتایج منفی را هم منتشر کنید. سخت‌افزار، commit، مدل، فرمان دقیق، prompt، وضعیت حافظه نهان، توان عملیاتی، زمان رسیدن به نخستین توکن، نرخ برخورد متخصص، بایت‌های خوانده‌شده و بررسی کیفیت را ثبت کنید؛ یک متغیر را تغییر دهید، آزمایش را تکرار کنید و گزارش خام را پیوست کنید. از [CONTRIBUTING.md](CONTRIBUTING.md) و [روش بنچمارک‌گیری](docs/benchmarking.md) شروع کنید و سپس یک [issue جدید](https://github.com/JustVugg/colibri/issues/new) ثبت کنید. یک شکست کنترل‌شده و قابل‌تکرار از یک عدد سرعت بالا و بی‌توضیح ارزشمندتر است.

## مستندات

| موضوع | سند |
|---|---|
| راه‌اندازی یک‌مرحله‌ای و نصب دستی در همه سیستم‌عامل‌ها | [quickstart.md](docs/quickstart.md) |
| راه‌اندازی با دستیار هوش مصنوعی و سرور MCP | [AI_SETUP.md](docs/AI_SETUP.md), [MCP_SERVER.md](docs/MCP_SERVER.md) |
| رابط برنامه‌نویسی (API): ‏OpenAI، ‏Anthropic، ابزارها و جایگاه‌های KV | [api.md](docs/api.md) |
| سامانه System One و مدل‌های تصمیم‌گیری | [systemone.md](docs/systemone.md), [laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md), [clef.md](docs/clef.md) |
| فایل‌های GGUF: معماری‌ها، دو حالت و نحوه پردازش بلوک‌ها توسط هر موتور | [gguf.md](docs/gguf.md) |
| مدل‌های مبتنی بر موتور Qwen3.6 (‏Flint، ‏Muse Spark Open و ‏LFM3-VL) و ‏Mistral-Large-4 | [qwen36.md](docs/qwen36.md), [mistral-large4.md](docs/mistral-large4.md) |
| رابط کاربری گفت‌وگو (`coli ui`) | [ui/README.md](ui/README.md) |
| رابط کاربری ترمینال (`coli tui`) | [tui.md](docs/tui.md) |
| Vulkan: سطح متخصص‌ها، زنجیره متراکم و کارت‌های گرافیکی بدون Resizable BAR | [vulkan.md](docs/vulkan.md) |
| CUDA و سطح CUDA در Qwen3.6 | [cuda.md](docs/cuda.md), [qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md) |
| پردازنده‌های Apple Silicon و سیستم‌عامل Windows | [metal.md](docs/metal.md), [windows.md](docs/windows.md) |
| تنظیمات بهینه‌سازی، حافظه نهان یادگیری و پیش‌واکشی (Prefetch) | [tuning.md](docs/tuning.md) |
| رمزگشایی حدسی: سرشاخه‌های MTP، جست‌وجوی prompt و دروازه کنترل | [speculative.md](docs/speculative.md) |
| استفاده از چند SSD و چند دستگاه | [multidisk.md](docs/multidisk.md), [cluster.md](docs/cluster.md) |
| معیارهای سنجش عملکرد و روش اندازه‌گیری | [benchmarks.md](docs/benchmarks.md), [benchmarking.md](docs/benchmarking.md) |
| همه گزینه‌ها و متغیرهای محیطی | [SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| پیش‌نویس‌های مبتنی بر دستور زبان و رابط‌های دودویی آزمایشی تعبیه‌سازی (Embedding ABI) | [grammar-draft.md](docs/grammar-draft.md), [segment-runtime.md](docs/segment-runtime.md), [edge-runtime.md](docs/edge-runtime.md) |

## ساختار مخزن

```
start-here.sh, START-HERE.bat   راه‌اندازی یک‌مرحله‌ای (Linux و macOS، Windows)
Makefile                        نقطه ورود ساخت و بررسی در ریشه مخزن
c/
├── colibri.c             GLM-5.2/5.3، Mistral-Large-4  (make glm)
├── glm53.c               GLM-5.3-Flash  (make glm53)
├── inkling.c             Inkling  (make inkling)
├── kimi_k3.c             Kimi K3  (make kimi_k3)
├── deepseek_v4.c         DeepSeek V4 Flash  (make deepseek-v4)
├── deepseek_v41.c        DeepSeek V4.1 Flash  (make deepseek_v41)
├── mimo.c                MiMo-V2.6 Flash و Pro  (make mimo)
├── qwen38.c              Qwen3.8-Flash-Next  (make qwen38)
├── qwen36.c              Qwen3.6، Qwen3-Coder، Qwen3.8-27B، Flint، Muse Spark،
│                         LFM3-VL و Clef  (make qwen36)
├── olmoe.c               OLMoE  (make olmoe)
├── qwenimage.c           Qwen-Image-2.1  (make qwenimage)
├── laya.c                Laya  (make laya)
├── gliner_decide.c       GLiNER2.5-Decide  (make gliner_decide)
├── tui.c                 رابط ترمینال، کلاینت coli serve  (make colibri-tui)
│
├── st.h, quant.h, idot.h        خواندن safetensors، رمزگشای مخزن‌ها، هسته‌های عدد صحیح
├── expert_ffn.h, expert_store.h هسته متخصص‌های مسیریابی‌شده و حافظه نهان جریانی متخصص‌ها
├── tok.h, json.h, compat.h      توکن‌ساز، JSON و لایه‌های سازگاری Windows/macOS
├── route_trace.h, kv_prefix.h   تله‌متری مسیریابی (.coli_usage)، استفاده مجدد از پیشوند KV
├── gguf.h, park.h               خواننده GGUF و کنارگذاشتن گفت‌وگو بین نوبت‌های عامل
├── decide_serve.h               بخش موتورهای تصمیم‌گیری در System One
│
├── backend_cuda.*, cu_tier.h, cuda_chain.cu   سطح و زنجیره اختیاری CUDA (CUDA=1)
├── backend_metal.*       سطح اختیاری Metal (METAL=1)
├── backend_vulkan.*, vk_tier.c, vk_chain.c   سطح Vulkan و زنجیره متراکم اختیاری (VK=1)
│
├── coli                  رابط خط فرمان برای کاربر
├── setup_*.py            راه‌اندازی یک‌مرحله‌ای: سخت‌افزار، فهرست مدل‌ها، دانلودها و روند کار
├── mcp_server.py         سرور MCP (`coli mcp`)
├── openai_server.py      درگاه HTTP سازگار با OpenAI و Anthropic
├── resource_plan.py      برنامه‌ریز RAM/VRAM پشت فرمان‌های coli plan و coli doctor
├── tools/                تبدیل، داده‌های آزمایشی و بنچمارک‌ها
└── tests/                آزمون‌های C و Python بدون وابستگی
ui/                       رابط گفت‌وگو (`coli web` و `coli ui`)
desktop/                  پوسته دسکتاپ Tauri پیرامون رابط گفت‌وگو
docker/                   تصویرهای کانتینر
docs/                     مستندات مرجع، آزمایش‌ها و رسانه‌ها
site/                     وب‌سایت پروژه
```

**یک فایل `.c` برای هر خانواده مدل و headerهای مشترک برای اجزای عمومی.** هر موتور فقط معماری خودش را مدیریت می‌کند و کار دیگری انجام نمی‌دهد؛ هر چیزی که دو موتور به آن نیاز داشته باشند در هدری قرار می‌گیرد که هر دو وارد می‌کنند؛ بنابراین یک اصلاح به‌طور هم‌زمان به همه آن‌ها می‌رسد. از ریشه مخزن، فرمان‌های `make`، `make check` و `make clean` به Makefile موتور ارجاع داده می‌شوند.

## پشتیبانی از پروژه

این پروژه به‌عنوان پروژه‌ای تک‌نفره روی لپ‌تاپی با ۱۲ هسته و 25 GB حافظه RAM آغاز شد؛ امروز اعداد آن از جامعه‌ای با رایانه‌های واقعی به دست می‌آیند. اگر برایتان مفید است:

- به مخزن ستاره بدهید و آن را به اشتراک بگذارید؛
- با اعداد بنچمارک سخت‌افزار خود issue ثبت کنید؛ داده‌های واقعی بیش از هر چیز دیگری به پیشرفت پروژه کمک می‌کنند؛
- برای گفت‌وگو درباره آزمایش‌ها، نتایج سخت‌افزاری و مسیرهای پژوهش به [جامعهٔ Discord](https://discord.gg/RXV83nSZdk) بپیوندید؛
- از طریق issueها GitHub برای حمایت مالی از توسعه یا اهدای سخت‌افزار ارتباط بگیرید.

## چرا نام «colibrì»؟

مرغ مگس‌خوار فقط چند گرم وزن دارد، در هوا یک‌جا می‌ماند و روزانه به هزار گل سر می‌زند. این موتور نیز یک غول 744 میلیاردپارامتری را با جیره‌ای در حد مرغ مگس‌خوار زنده نگه می‌دارد: 25 GB حافظه RAM، دوازده هسته CPU و مقدار زیادی صبر برای خواندن دیسک.

## قدردانی‌ها

این موتور یک موتور است؛ ذهن‌هایی که اجرا می‌کند هدیه‌اند. از تیم‌هایی که وزن‌های مدل‌های خود را به‌صورت آزاد منتشر می‌کنند سپاسگزاریم: **Z.ai** (GLM)، **Moonshot AI** (Kimi)، **Alibaba Qwen**، **DeepSeek**، **Xiaomi** (MiMo)، **Thinking Machines** (Inkling)، **Allen AI** (OLMoE)، **Convai Innovations** (Laya)، **fastino** (GLiNER2.5-Decide) و **Cloudflare** (Clef)؛ و از همهٔ کسانی که مخزن‌های تبدیل‌شده را منتشر می‌کنند و مشارکت‌کنندگانی که بنچمارک گرفته‌اند، منشأ خطا را با bisect پیدا کرده‌اند، اجرای atlas را تکرار کرده‌اند یا وصله‌ای فرستاده‌اند. کدهای شخص ثالث در این مخزن و مجوزهای آن‌ها: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

آزمایش‌های جای‌دهی متخصص‌ها، فشرده‌سازی و مسیریابی پروژه همچنین بر ایده‌ها و شواهد پژوهش‌ها و سامانه‌های متن‌باز زیر تکیه دارند:

- [REAP](https://github.com/CerebrasResearch/reap) و [EASY-EP](https://github.com/RUCAIBox/EASYEP) برای اهمیت متخصص‌ها بر اساس خروجی و دامنه کاربرد.
- [SERE](https://github.com/JL-Cheng/SERE) برای مسیریابی مجدد متخصص‌ها بر اساس شباهت و [ReMoE](https://github.com/BUAA-OSCAR/ReMoE) برای تنظیم دقیق مسیریاب با آگاهی از محل داده در حافظه نهان.
- [MC-SMoE](https://github.com/UNITES-Lab/MC-SMoE) برای ادغام و فشرده‌سازی متخصص‌ها با راهنمایی مسیریابی.
- [MoBE](https://github.com/inclusionAI/MoBE) و [D²-MoE](https://github.com/lliai/D2MoE) برای پایه‌های مشترک متخصص‌ها و deltaهای کم‌رتبه متخصص‌ها.
- [HybriMoE](https://github.com/PKU-SEC-Lab/HybriMoE) برای زمان‌بندی ترکیبی متخصص‌ها روی CPU/GPU، [ScMoE](https://arxiv.org/abs/2404.05019) برای هم‌پوشانی ارتباط متخصص‌ها با محاسبه و [OD-MoE](https://arxiv.org/abs/2512.03927) برای بارگذاری توزیع‌شده و درخواستی متخصص‌ها.
- [vLLM](https://github.com/vllm-project/vllm)، [llama.cpp](https://github.com/ggml-org/llama.cpp) و [kTransformers](https://github.com/kvcache-ai/ktransformers) برای سامانه‌های استنتاج باز و کارهای انتقال متخصص‌ها که مقایسه‌ها را قابل‌تکرار می‌کنند.

این موتور فقط بر ایده‌ها متکی نیست و از کار مهندسی عملی نیز بهره می‌برد. هر یک از موارد زیر اکنون در درخت کد استفاده یا بازپیاده‌سازی شده است:

- [safetensors](https://github.com/huggingface/safetensors): قالب مخزنی که همه موتورها می‌خوانند (`c/st.h`)، از جمله نوع‌داده‌های fp8 و I64.
- [tiktoken](https://github.com/openai/tiktoken): فایل `c/tok.h` تابع `byte_pair_encode` آن را دقیقاً بازپیاده‌سازی می‌کند و در هر مرحله جفت مجاور را ادغام می‌کند که شناسه واژگانِ حاصل از به‌هم‌چسباندن آن‌ها کمترین مقدار را دارد؛ بنابراین واژگان مشتق‌شده از tiktoken به فهرست merges نیاز ندارند.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): زیرمجموعه دستور زبان GBNF در `c/grammar.h` از نحو و PDA مبتنی بر مجموعه پشته‌های آن پیروی می‌کند و مسیر Metal از ترفند اقامت حافظه `newBufferWithBytesNoCopy` آن بهره می‌برد.
- [vLLM](https://github.com/vllm-project/vllm): مرجع معنای خروجی است که موتور، موقعیت‌به‌موقعیت با آن تطبیق می‌دهد (برای نمونه، جایگاه نرمال‌سازی نهایی نسبت به سرِ LM).
- [transformers](https://github.com/huggingface/transformers): مرجع صحت؛ CI خروجی یک مدل با مقداردهی اولیه تصادفی را توکن‌به‌توکن با آن بازتولید می‌کند.
- [DietGPU](https://github.com/facebookresearch/dietgpu): کدک GPU از نوع ANS که پشت سطح آزمایشی متخصص‌های فشرده قرار دارد (`COLI_ANS`).
- [rocWMMA](https://github.com/ROCm/rocWMMA): backend مبتنی بر HIP، APIهای fragment و `mma_sync` از `nvcuda::wmma` در CUDA را به آن نگاشت می‌کند (`c/backend_gpu_compat.h`) و به همین دلیل یک فایل منبع `.cu` می‌تواند برای هر دو سازنده کامپایل شود.

## مجوز

Apache 2.0، حق نشر 2026 متعلق به Vincenzo Fornaro. [LICENSE](LICENSE) و [NOTICE](NOTICE) را ببینید. هر مدل مجوزی را حفظ می‌کند که سازندگانش برای آن تعیین کرده‌اند (وزن‌های GLM-5.2 از سوی Z.ai با مجوز MIT منتشر شده‌اند؛ Qwen-Image-2.1 فقط برای استفاده غیرتجاری مجاز است).