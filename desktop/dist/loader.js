// What the window shows while it starts colibri: it asks the Rust side for the
// step it is at (`status`) and offers to start again (`retry`) when one failed.
// The bird is the chat page's pixel mascot (ui/index.html's poses and colours), flying while colibri starts.
(function () {
  var it = (navigator.language || "").toLowerCase().indexOf("it") === 0;
  var coli = navigator.userAgent.indexOf("Windows") >= 0 ? "coli.cmd" : "coli";
  var T = it ? {
    python: "Preparo colibri…",
    checking: "Cerco il modello…",
    starting: "Avvio {d}…",
    loading: "Il modello si sta caricando… {d} s",
    waiting: "Aspetto il server su {d}…",
    page: "Apro colibri…",
    tag: "l'IA in locale, sul tuo computer",
    no_python: "Python 3 non c'è su questo computer.",
    no_python_hint: "Il launcher e il server di colibri sono in Python. Installalo da python.org spuntando \"Add python.exe to PATH\", poi Riprova.",
    no_coli: "Non trovo coli.",
    no_coli_hint: "Questo programma va nella cartella di colibri, accanto a <code>coli</code>.",
    no_ui: "La pagina della chat non c'è (ui/server.py).",
    no_port: "Nessuna porta libera fra 18790 e 18799.",
    start_failed: "Il server non è partito.",
    ui_failed: "Il server della pagina si è fermato.",
    waiting_hint: "Controlla l'indirizzo dato con --backend.",
    retry: "Riprova"
  } : {
    python: "Getting colibri ready…",
    checking: "Looking for the model…",
    starting: "Starting {d}…",
    loading: "The model is loading… {d} s",
    waiting: "Waiting for the server at {d}…",
    page: "Opening colibri…",
    tag: "local AI, on your computer",
    no_python: "Python 3 is not on this computer.",
    no_python_hint: "colibri's launcher and server are Python. Install it from python.org with \"Add python.exe to PATH\" ticked, then Retry.",
    no_coli: "coli is not here.",
    no_coli_hint: "This program goes in the colibri folder, next to <code>coli</code>.",
    no_ui: "The chat page is missing (ui/server.py).",
    no_port: "No free port between 18790 and 18799.",
    start_failed: "The server did not start.",
    ui_failed: "The chat page's server stopped.",
    waiting_hint: "Check the address given with --backend.",
    retry: "Retry"
  };
  document.documentElement.lang = it ? "it" : "en";
  var $ = function (id) { return document.getElementById(id); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return "&#" + c.charCodeAt(0) + ";"; }); };
  var fill = function (s, d) { return s.replace("{d}", d).split("{c}").join(coli); };
  $("retry").textContent = T.retry;
  $("tag").textContent = T.tag;

  // the wordmark, one letter after another
  "colibrì".split("").forEach(function (ch, i) {
    var s = document.createElement("span");
    s.textContent = ch;
    s.style.animationDelay = (0.08 * i) + "s, " + (1 + 0.04 * i) + "s";
    $("word").appendChild(s);
  });

  // the bird: two wing frames, a bob, a trail of pixels behind its tail; it lies down when something failed
  var POSES = {"fly1":["....................","....................","....................",".......MMMMMM.......",".......MMMMMM....LL.",".....MMMMMMMMMM.LLL.",".....MMMMMMMMMMLL...",".OOOOOOTTTTWWTTLL...",".OOOOOOTTTTWWTLL....",".......TTTTTTTLL....",".......TTTTTTLL.....",".......TTTTTTLL.....",".......TTTTTTTT.....",".......TTTTTTTT.....",".......TTTTTTTT.....","........TTTTTT......",".........TT.TT......","....................","....................","...................."],"fly2":["....................","....................","....................",".......MMMMMM.......",".......MMMMMM.......",".....MMMMMMMMMM.....",".....MMMMMMMMMM.....",".OOOOOOTTTTWWTT.....",".OOOOOOTTTTWWTT.....",".......TTTTTTTT.....",".......TTTTTTTT.....",".......TTTTTTLLL....",".......TTTTTTLLL....",".......TTTTTTTTLL...",".......TTTTTTTTLL...","........TTTTTT..LL..",".........TT.TT...LL.","....................","....................","...................."],"stand":["....................","....................","....................","....................",".......MMMMMM.......",".......MMMMMM.......",".....MMMMMMMMMM.....",".....MMMMMMMMMM.....",".OOOOOOTTTTWWTT.....",".OOOOOOTTTTWWTT.....",".......TTTTTTTT.....",".......TTTTTTLL.....",".......TTTTTTLLL....",".......TTTTTTLLL....",".......TTTTTTTLL....",".......TTTTTTTT.....","........TTTTTT......","........TT..TT......","........TT..TT......","......TTTT..TTTT...."],"lie":["....................","....................","....................","....................","....................","....................","....................","....................","....................","....................","....................","....................","......MMMMMM........","......MMMMMM......TT","....MMMMMMMMMML...TT","....MMMMMMMMMMLL.TT.","OOOOOOTTTTWWTTLLTTT.","OOOOOOTTTTWWTTTTTTTT","......TTTTTTTTTTTT..","......TTTTTTTTTTTT.."],"cheer":["....................","....................","....................","....................",".......MMMMMM.......",".......MMMMMM.......",".....MMMMMMMMMM.LL..",".....MMMMMMMMMMLL...",".OOOOOOTTTTWWTTLL...",".OOOOOOTTTTWWTLL....",".......TTTTTTTLL....",".......TTTTTTLL.....",".......TTTTTTLL.....",".......TTTTTTTT.....",".......TTTTTTTT.....",".......TTTTTTTT.....","........TTTTTT......","........TT..TT......","........TT..TT......","......TTTT..TTTT...."]};
  var COL = { D: "#00808f", M: "#d43fce", O: "#fd8c21", W: "#f6fcfc", T: "#00a8be", L: "#72daeb", R: "#6e1e3c", Y: "#f0a528", G: "#969696" };
  var bird = $("bird"), g = bird.getContext("2d"), stars = $("stars"), sg = stars.getContext("2d");
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches, bad = false, sparks = [], dots = [];
  function pose(name) {
    g.clearRect(0, 0, 20, 20);
    POSES[name].forEach(function (row, y) {
      for (var x = 0; x < row.length; x++) {
        var c = row[x];
        if (c !== "." && c !== "G") { g.fillStyle = COL[c]; g.fillRect(x, y, 1, 1); }
      }
    });
  }
  function size() {
    stars.width = innerWidth * devicePixelRatio; stars.height = innerHeight * devicePixelRatio;
    dots = [];
    for (var i = 0; i < 70; i++) dots.push({ x: Math.random(), y: Math.random(), p: Math.random() * 6.28, s: Math.random() < .2 ? 3 : 2 });
  }
  addEventListener("resize", size);
  size();
  var t0 = performance.now();
  function frame(now) {
    var t = (now - t0) / 1000, k = devicePixelRatio;
    sg.clearRect(0, 0, stars.width, stars.height);
    dots.forEach(function (d) {   // a slow twinkle
      sg.globalAlpha = 0.12 + 0.18 * (0.5 + 0.5 * Math.sin(t * 1.3 + d.p));
      sg.fillStyle = "#9fdede";
      sg.fillRect(Math.round(d.x * stars.width), Math.round(d.y * stars.height), d.s * k, d.s * k);
    });
    if (bad) {
      pose("lie");
      bird.style.transform = "";
    } else {
      pose(Math.floor(t * 9) % 2 ? "fly1" : "fly2");
      var bob = still ? 0 : Math.sin(t * 3.1) * 7, tilt = still ? 0 : Math.sin(t * 1.6) * 3;
      bird.style.transform = "translateY(" + bob.toFixed(1) + "px) rotate(" + tilt.toFixed(1) + "deg)";
      if (!still && Math.random() < 0.55) {   // pixels off the tail, drifting back and fading
        var r = bird.getBoundingClientRect();
        sparks.push({ x: r.left + r.width * 0.78, y: r.top + r.height * (0.45 + Math.random() * 0.3), vx: 0.6 + Math.random() * 1.4,
                      vy: (Math.random() - 0.5) * 0.5, life: 1, c: ["#72daeb", "#38c6c6", "#d43fce", "#fd8c21"][Math.floor(Math.random() * 4)] });
      }
    }
    sparks = sparks.filter(function (s) { return s.life > 0; });
    sparks.forEach(function (s) {
      s.x += s.vx; s.y += s.vy; s.life -= 0.018;
      sg.globalAlpha = Math.max(0, s.life) * 0.9;
      sg.fillStyle = s.c;
      var px = Math.round(3 + 3 * s.life) * k;
      sg.fillRect(Math.round(s.x * k), Math.round(s.y * k), px, px);
    });
    sg.globalAlpha = 1;
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  var shown = "", swapT = 0;
  function say(line) {
    var el = $("status");
    if (el.textContent === line) return;
    if (!el.textContent) { el.textContent = line; return; }
    el.classList.add("swap");
    clearTimeout(swapT);
    swapT = setTimeout(function () { el.textContent = line; el.classList.remove("swap"); }, 180);
  }
  function show(st) {
    var key = st.key || "python", d = st.detail || "";
    var line = st.bad && key === "waiting" ? fill(T.waiting, d) : fill(T[key] || key, d);
    var now = key + "|" + d + "|" + st.bad;
    if (now === shown) return;
    shown = now;
    say(line);
    bad = !!st.bad && key !== "waiting";
    document.body.className = st.bad ? "bad" : "";
    var hint = T[key + "_hint"];
    $("hint").hidden = !(st.bad && hint);
    if (hint) $("hint").innerHTML = fill(hint, esc(d));
    var log = st.bad && d && key !== "waiting" && key !== "no_ui";
    $("detail").hidden = !log;
    $("detail").textContent = log ? d : "";
    $("retry").hidden = !(st.bad && key !== "waiting");
  }

  function invoke(cmd) {
    var ipc = window.__TAURI_INTERNALS__;
    return ipc ? ipc.invoke(cmd) : Promise.reject(new Error("no ipc"));
  }

  function poll() {
    invoke("status").then(show, function () {}).then(function () { setTimeout(poll, 300); });
  }

  $("retry").onclick = function () {
    shown = "";
    $("retry").hidden = true;
    invoke("retry");
  };
  show({ key: "python" });
  poll();
})();
