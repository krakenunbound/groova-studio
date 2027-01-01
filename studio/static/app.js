(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const audioEl = $("audioEl");
  const stageCanvas = $("audioStageCanvas");
  const stageCtx = stageCanvas.getContext("2d");
  const deckCover = $("deckCoverCanvas");

  // State
  let presets = [];
  let historyItems = [];
  let currentTrack = null;
  let wavePeaks = [];
  let activeJobId = null;
  let activeJobState = null;
  let isLivePreviewing = false;
  let vizMode = "waveform"; // waveform | spectrum | scope
  let sheetMode = "lyrics";
  let libFilter = "all";
  let abState = { stage: 0, a: null, b: null }; // 0=off, 1=setA, 2=looping
  let compareSlot = { a: null, b: null };
  let isDraggingSeek = false;
  let peakCaps = new Float32Array(64);
  let lastTokenReq = 0;
  let tokenTimer = null;
  let draftTimer = null;
  let lastBudget = null;
  let activeAccelTier = "eager";
  let measuredRt40 = null;
  let archVocalMode = "vocal";
  let tapTimes = [];
  const DRAFT_KEY = "groova_studio_draft_v1";

  function playDoneChime() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      const ac = new AC();
      const now = ac.currentTime;
      [523.25, 659.25, 783.99].forEach((freq, idx) => {
        const osc = ac.createOscillator();
        const gain = ac.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.09);
        gain.gain.setValueAtTime(0.001, now + idx * 0.09);
        gain.gain.exponentialRampToValueAtTime(0.08, now + idx * 0.09 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.09 + 0.42);
        osc.connect(gain);
        gain.connect(ac.destination);
        osc.start(now + idx * 0.09);
        osc.stop(now + idx * 0.09 + 0.45);
      });
      setTimeout(() => ac.close().catch(() => {}), 900);
    } catch {}
  }

  function estimateSongSeconds(lyricsText, styleText) {
    const low = (lyricsText || "").toLowerCase();
    if (!lyricsText.trim()) return 60;
    if (low.includes("[instrumental]")) return 95;
    const sections = parseSections(lyricsText);
    const lines = sections.reduce((acc, s) => acc + s.lines, 0);
    // Only count true empty instrumental sections (intro/inst/outro with no sung lines)
    const emptyInstCount = sections.filter(
      (s) => (s.cls === "arr-inst" || s.cls === "arr-intro" || s.cls === "arr-outro") && s.lines === 0
    ).length;
    const bpmMatch = (styleText || "").match(/(\d{2,3})\s*bpm/i);
    const bpm = bpmMatch ? Math.max(60, Math.min(180, Number(bpmMatch[1]))) : 108;
    // Calibrated against real GroovaMusic output (73 sung lines ≈ 296.6s -> ~3.9s/line at ~110 BPM)
    const tempoScale = Math.max(0.78, Math.min(1.3, 108 / bpm));
    const raw = (lines * 3.9 + emptyInstCount * 6 + 6) * tempoScale;
    return Math.round(Math.max(20, Math.min(390, raw)));
  }

  function scheduleSaveDraft() {
    clearTimeout(draftTimer);
    draftTimer = setTimeout(() => {
      try {
        const draft = {
          title: $("title").value,
          stylePrompt: $("stylePrompt").value,
          lyrics: $("lyrics").value,
          autoDuration: $("autoDuration").checked,
          maxSeconds: Number($("maxSeconds").value),
          steps: Number($("steps").value),
          cfg: Number($("cfg").value),
          autoRandomSeed: $("autoRandomSeed").checked,
          seed: $("seed").value,
          cot: $("cot").checked,
          abcMaxTokens: Number($("abcMaxTokens").value),
          abcTemp: Number($("abcTemp").value),
          abcTopP: Number($("abcTopP").value),
          minSeconds: Number($("minSeconds").value),
          cfgZeroStar: $("cfgZeroStar").checked,
          apgSwitch: Number($("apgSwitch").value),
          apgEta: Number($("apgEta").value),
          apgMomentum: Number($("apgMomentum").value),
          apgNorm: Number($("apgNorm").value),
        };
        localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
      } catch {}
    }, 300);
  }

  function restoreDraft() {
    try {
      const raw = localStorage.getItem(DRAFT_KEY);
      if (!raw) return false;
      const d = JSON.parse(raw);
      if (typeof d.title === "string") $("title").value = d.title;
      if (typeof d.stylePrompt === "string") $("stylePrompt").value = d.stylePrompt;
      if (typeof d.lyrics === "string") $("lyrics").value = d.lyrics;
      if (typeof d.autoDuration === "boolean") $("autoDuration").checked = d.autoDuration;
      if (d.maxSeconds) $("maxSeconds").value = d.maxSeconds;
      if (d.steps) $("steps").value = d.steps;
      if (d.cfg) $("cfg").value = d.cfg;
      if (typeof d.autoRandomSeed === "boolean") $("autoRandomSeed").checked = d.autoRandomSeed;
      if (d.seed !== undefined) $("seed").value = d.seed;
      if (typeof d.cot === "boolean") $("cot").checked = d.cot;
      if (d.abcMaxTokens) $("abcMaxTokens").value = d.abcMaxTokens;
      if (d.abcTemp !== undefined) $("abcTemp").value = d.abcTemp;
      if (d.abcTopP !== undefined) $("abcTopP").value = d.abcTopP;
      if (d.minSeconds !== undefined) $("minSeconds").value = d.minSeconds;
      if (typeof d.cfgZeroStar === "boolean") $("cfgZeroStar").checked = d.cfgZeroStar;
      if (d.apgSwitch !== undefined) $("apgSwitch").value = d.apgSwitch;
      if (d.apgEta !== undefined) $("apgEta").value = d.apgEta;
      if (d.apgMomentum !== undefined) $("apgMomentum").value = d.apgMomentum;
      if (d.apgNorm !== undefined) $("apgNorm").value = d.apgNorm;
      return Boolean(d.stylePrompt || d.lyrics);
    } catch {
      return false;
    }
  }

  // Web Audio graph
  let audioCtx = null;
  let sourceNode = null;
  let masterAnalyser = null;
  let analyserL = null;
  let analyserR = null;
  let freqData = null;
  let timeDataL = null;
  let timeDataR = null;
  let rafId = null;

  const SKELETONS = {
    pop: "[intro]\n\n[verse]\n\n\n[pre-chorus]\n\n\n[chorus]\n\n\n[verse]\n\n\n[chorus]\n\n\n[bridge]\n\n\n[chorus]\n\n\n[outro]",
    ballad: "[intro]\n\n[verse]\n\n\n[chorus]\n\n\n[verse]\n\n\n[chorus]\n\n\n[outro]",
    funk: "[intro]\n\n[verse]\n\n\n[chorus]\n\n\n[inst]\n\n\n[verse]\n\n\n[chorus]\n\n\n[outro]",
    cinema: "[intro]\n\n[verse]\n\n\n[inst]\n\n\n[bridge]\n\n\n[chorus]\n\n\n[outro]",
    instrumental: "[instrumental]",
  };

  const ARCH_INSTRUMENTS = [
    "warm Rhodes electric piano",
    "fingerpicked acoustic guitar",
    "analog sequenced arpeggios",
    "upright acoustic bass",
    "gritty pulsing synth bass",
    "brushed jazz drums",
    "crisp vintage drum machine",
    "ghosted parade snare",
    "saturated electric guitar",
    "sighing pedal steel",
    "warm clarinet",
    "bright brass horn section",
    "felt piano",
    "guzheng arpeggios",
    "breathy dizi flute",
    "layered cello strings",
    "delicate glass percussion",
    "nylon-string guitar",
    "clavinet punches",
    "shimmering synth pads",
  ];
  const selectedInstruments = new Set([
    "warm Rhodes electric piano",
    "upright acoustic bass",
    "brushed jazz drums",
  ]);

  const SURPRISE_RECIPES = [
    {
      title: "Rainy Tram to Shibuya",
      style: "Atmospheric Lo-Fi Jazz Fusion at a steady 94 BPM. Warm Rhodes chords and soft vinyl crackle open, rounded upright bass and brushed snare lock into a laid-back pocket, delicate flute replies lift the chorus, subtle tape saturation and intimate late-night room tone.",
      lyrics: "[intro]\n\n[verse]\nNeon blurs across the wet glass pane\nLast train hums along the silver lane\nCoins are jingling in my wool coat pocket\nHeadphones warm against the quiet rocket\n\n[chorus]\nRide until the city turns to gold\nStories left behind and still untold\nEvery corner holds a soft refrain\nDancing slowly through the midnight rain\n\n[outro]",
    },
    {
      title: "Harbor Brass Parade",
      style: "Constant 102 BPM. New Orleans Second-Line Funk. Ghosted parade snare, syncopated sousaphone, clavinet stabs, and warm trombone answers opening into a jubilant horn chorus. Clear English male lead in the pocket with clipped verses and call-and-response hooks.",
      lyrics: "[intro]\n\n[verse]\nMorning ferry whistles on the bay\nSunlit cobbles waking up the day\nSnare drum rolls from alley to the square\nEverybody leaning in the air\n\n[chorus]\nSound the horn and let the river roll\nFeel that rhythm waking up your soul\nStep in time and pass the beat along\nEvery street becomes a brass-band song\n\n[inst]\n\n[outro]",
    },
    {
      title: "Glass Observatory",
      style: "Pure instrumental, no vocals. Cinematic post-rock at 106 BPM starting with delay-drenched clean electric guitar and soft felt piano, swelling with tom-driven drums, soaring cello harmonies, and warm analog tape saturation before settling into hushed harmonics.",
      lyrics: "[instrumental]",
    },
    {
      title: "Amber Cassette",
      style: "Nocturnal Trip-Hop at 84 BPM. Dusty breakbeat drums, deep sub bass, eerie reversed piano chords, and warm vinyl hiss. Smoky, weathered female alto singing close-miked intimate verses with whispered doubles and sparse echoing chorus hooks.",
      lyrics: "[intro]\n\n[verse]\nTape reels turning in the kitchen glow\nShadows leaning where the floorboards go\nWrite a message on the dusty glass\nCounting every slow minute that passed\n\n[pre-chorus]\nKeep the dial steady on the floor\nListen for the hum behind the door\n\n[chorus]\nPlay it back until the static clears\nSave the warmth of all our quiet years\nLow and steady like a drifting tide\nNothing left to chase and none to hide\n\n[outro]",
    },
    {
      title: "Copper Porch Lantern",
      style: "Tender Western Folk with Americana warmth at 82 BPM. Fingerpicked acoustic guitar and sighing pedal steel open, upright bass grounds the verses, strummed acoustic guitar and singing fiddle lift the chorus. Husky male vocal moving from breathy intimacy to a bright final chorus, close dry studio room tone.",
      lyrics: "[intro]\n\n[verse]\nCedar smoke drifts over pasture stone\nOld hound dreaming by the welcome cone\nEvening trains call out beyond the ridge\nWater humming underneath the bridge\n\n[chorus]\nKeep a quiet lantern by the door\nGood roads always bring us back for more\nSimple chords and cedar in the air\nEverything we need is waiting there\n\n[outro]",
    },
  ];

  // Utility
  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + String(s).padStart(2, "0");
  }

  function fmtEta(sec) {
    if (!Number.isFinite(sec) || sec <= 0) return "Finishing...";
    if (sec < 60) return `~${Math.round(sec)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return `~${m}m ${String(s).padStart(2, "0")}s`;
  }

  function hashStr(str) {
    let h = 2166136261 >>> 0;
    const s = String(str || "groova");
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Deterministic mid-century vinyl / harmonic sleeve artwork
  function drawCoverArt(canvas, seedVal, titleText = "") {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const seed = hashStr(`${seedVal ?? 42}-${titleText}`);
    const rand = mulberry32(seed);

    const palettes = [
      ["#1A1512", "#FF5520", "#F0B429", "#F3ECE1"],
      ["#111518", "#38D389", "#E7D5B8", "#0F2922"],
      ["#191213", "#E85D4A", "#D8B98A", "#2C1B18"],
      ["#121316", "#F0B429", "#7FB2D8", "#F3ECE1"],
      ["#161411", "#FF6B3D", "#8EC5B6", "#EDE4D4"],
      ["#14110F", "#D97736", "#E5C69A", "#38D389"],
    ];
    const pal = palettes[seed % palettes.length];

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal[0];
    ctx.fillRect(0, 0, w, h);

    // Subtle radial wash
    const g = ctx.createRadialGradient(
      w * (0.2 + rand() * 0.6),
      h * (0.2 + rand() * 0.6),
      w * 0.05,
      w * 0.5,
      h * 0.5,
      w * 0.72
    );
    g.addColorStop(0, pal[1] + "55");
    g.addColorStop(1, "transparent");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    // Concentric vinyl grooves
    const cx = w / 2;
    const cy = h / 2;
    const rings = 5 + Math.floor(rand() * 5);
    for (let i = 0; i < rings; i++) {
      const r = w * (0.14 + (i / rings) * 0.34);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = i % 2 === 0 ? "rgba(243,236,225,0.16)" : pal[1] + "66";
      ctx.lineWidth = Math.max(1, w * 0.009);
      ctx.stroke();
    }

    // Harmonic wedge / arc motif
    const arcs = 2 + Math.floor(rand() * 3);
    for (let i = 0; i < arcs; i++) {
      const start = rand() * Math.PI * 2;
      const span = 0.55 + rand() * 1.45;
      const r = w * (0.22 + rand() * 0.24);
      ctx.beginPath();
      ctx.arc(cx, cy, r, start, start + span);
      ctx.strokeStyle = i === 0 ? pal[1] : pal[2];
      ctx.lineWidth = Math.max(2, w * (0.025 + rand() * 0.03));
      ctx.lineCap = "round";
      ctx.stroke();
    }

    // Inner label disc
    ctx.beginPath();
    ctx.arc(cx, cy, w * 0.14, 0, Math.PI * 2);
    ctx.fillStyle = pal[1];
    ctx.fill();

    ctx.beginPath();
    ctx.arc(cx, cy, w * 0.035, 0, Math.PI * 2);
    ctx.fillStyle = pal[0];
    ctx.fill();
  }

  // Navigation Tabs
  function switchView(name) {
    document.querySelectorAll(".mode-tab").forEach((btn) => {
      const active = btn.dataset.view === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".view-pane").forEach((pane) => {
      pane.classList.toggle("hidden", pane.id !== `view-${name}`);
    });
    if (window.location.hash !== `#${name}`) {
      history.replaceState(null, "", `#${name}`);
    }
    if (name === "studio") {
      updateArrangement();
      scheduleTokenize();
    }
    if (name === "library") renderLibrary();
    if (name === "architect") compileArchitectPrompt();
  }

  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  $("brandHome").addEventListener("click", () => switchView("studio"));
  $("openArchitectBtn").addEventListener("click", () => switchView("architect"));
  $("viewAllLibBtn").addEventListener("click", () => switchView("library"));

  // Keyboard shortcuts modal
  $("shortcutsBtn").addEventListener("click", () => $("shortcutsDialog").showModal());
  $("closeShortcutsBtn").addEventListener("click", () => $("shortcutsDialog").close());
  $("shortcutsDialog").addEventListener("click", (e) => {
    if (e.target === $("shortcutsDialog")) $("shortcutsDialog").close();
  });

  // Web Audio setup (lazy on first user playback)
  function ensureAudioGraph() {
    if (audioCtx) {
      if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
      return;
    }
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      sourceNode = audioCtx.createMediaElementSource(audioEl);
      masterAnalyser = audioCtx.createAnalyser();
      masterAnalyser.fftSize = 256;
      masterAnalyser.smoothingTimeConstant = 0.78;

      const splitter = audioCtx.createChannelSplitter(2);
      analyserL = audioCtx.createAnalyser();
      analyserR = audioCtx.createAnalyser();
      analyserL.fftSize = 256;
      analyserR.fftSize = 256;
      analyserL.smoothingTimeConstant = 0.65;
      analyserR.smoothingTimeConstant = 0.65;

      sourceNode.connect(masterAnalyser);
      masterAnalyser.connect(audioCtx.destination);
      sourceNode.connect(splitter);
      splitter.connect(analyserL, 0);
      splitter.connect(analyserR, 1);

      freqData = new Uint8Array(masterAnalyser.frequencyBinCount);
      timeDataL = new Uint8Array(analyserL.fftSize);
      timeDataR = new Uint8Array(analyserR.fftSize);
    } catch (err) {
      console.warn("Web Audio graph unavailable:", err);
    }
  }

  function resizeStageCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = stageCanvas.clientWidth || 560;
    const h = stageCanvas.clientHeight || 92;
    const targetW = Math.floor(w * dpr);
    const targetH = Math.floor(h * dpr);
    if (stageCanvas.width !== targetW || stageCanvas.height !== targetH) {
      stageCanvas.width = targetW;
      stageCanvas.height = targetH;
    }
    stageCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function updateVuAndAmbient() {
    const isPlaying = !audioEl.paused && !audioEl.ended && audioEl.src;
    if (!isPlaying || !analyserL || !analyserR) {
      $("vuL").style.height = "0%";
      $("vuR").style.height = "0%";
      document.documentElement.style.setProperty("--energy", "0");
      return;
    }
    analyserL.getByteTimeDomainData(timeDataL);
    analyserR.getByteTimeDomainData(timeDataR);
    let sumL = 0;
    let sumR = 0;
    for (let i = 0; i < timeDataL.length; i++) {
      const vl = (timeDataL[i] - 128) / 128;
      const vr = (timeDataR[i] - 128) / 128;
      sumL += vl * vl;
      sumR += vr * vr;
    }
    const rmsL = Math.min(1, Math.sqrt(sumL / timeDataL.length) * 2.45);
    const rmsR = Math.min(1, Math.sqrt(sumR / timeDataR.length) * 2.45);
    $("vuL").style.height = Math.round(rmsL * 100) + "%";
    $("vuR").style.height = Math.round(rmsR * 100) + "%";
    document.documentElement.style.setProperty("--energy", ((rmsL + rmsR) * 0.5).toFixed(3));
  }

  function drawWaveformFrame() {
    const { w, h } = resizeStageCanvas();
    stageCtx.clearRect(0, 0, w, h);

    // Subtle center datum line
    const mid = h / 2;
    stageCtx.strokeStyle = "rgba(243, 236, 225, 0.08)";
    stageCtx.lineWidth = 1;
    stageCtx.beginPath();
    stageCtx.moveTo(0, mid);
    stageCtx.lineTo(w, mid);
    stageCtx.stroke();

    // If actively generating and NOT listening to another track, show live painting waveform
    const showGenPeaks =
      activeJobState &&
      activeJobState.status === "generating" &&
      activeJobState.peaks &&
      activeJobState.peaks.length > 0 &&
      (isLivePreviewing || !currentTrack);

    if (showGenPeaks) {
      const peaks = activeJobState.peaks;
      const expectedBars = Math.max(peaks.length, Math.round(activeJobState.max_seconds / 0.5));
      const gap = 2;
      const barW = Math.max(2, (w - gap * (expectedBars - 1)) / expectedBars);
      const maxP = Math.max(0.08, ...peaks);

      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.max(0.08, peaks[i] / maxP) * (h * 0.8);
        const x = i * (barW + gap);
        stageCtx.fillStyle = "#FF5520";
        stageCtx.beginPath();
        stageCtx.roundRect(x, mid - amp / 2, barW, amp, 2);
        stageCtx.fill();
      }
      $("stageOverlayMsg").textContent = `Live ${activeJobState.audio_sec_generated.toFixed(1)}s / ${activeJobState.max_seconds}s`;
      $("stageOverlayMsg").classList.remove("hidden");
      return;
    }

    $("stageOverlayMsg").classList.add("hidden");
    const dur = audioEl.duration || currentTrack?.duration_sec || 0;
    const progress = dur > 0 ? Math.min(1, audioEl.currentTime / dur) : 0;
    const bars = wavePeaks.length
      ? wavePeaks
      : Array.from({ length: 120 }, (_, i) => {
          const x = i / 120;
          return 0.14 + 0.34 * Math.abs(Math.sin(x * Math.PI * 3.1)) * (0.55 + 0.45 * Math.sin(i * 0.42));
        });

    const gap = 2;
    const barW = Math.max(2, (w - gap * (bars.length - 1)) / bars.length);

    for (let i = 0; i < bars.length; i++) {
      const amp = Math.max(0.06, bars[i]) * (h * 0.82);
      const x = i * (barW + gap);
      const pct = i / bars.length;
      if (pct <= progress && currentTrack) {
        stageCtx.fillStyle = "#FF5520";
      } else {
        stageCtx.fillStyle = wavePeaks.length
          ? "rgba(243, 236, 225, 0.28)"
          : "rgba(243, 236, 225, 0.11)";
      }
      stageCtx.beginPath();
      stageCtx.roundRect(x, mid - amp / 2, barW, amp, 2);
      stageCtx.fill();
    }

    // Playhead cursor
    if (currentTrack && dur > 0) {
      const px = progress * w;
      stageCtx.fillStyle = "#F3ECE1";
      stageCtx.fillRect(px - 1, 0, 2, h);
    }
  }

  function drawSpectrumFrame() {
    const { w, h } = resizeStageCanvas();
    stageCtx.clearRect(0, 0, w, h);
    $("stageOverlayMsg").classList.add("hidden");

    const count = 64;
    const gap = 2;
    const barW = Math.max(2, (w - gap * (count - 1)) / count);

    if (masterAnalyser && freqData && !audioEl.paused) {
      masterAnalyser.getByteFrequencyData(freqData);
    }

    for (let i = 0; i < count; i++) {
      const srcIdx = Math.min(freqData ? freqData.length - 1 : 0, Math.floor(Math.pow(i / count, 1.35) * 96));
      const val = masterAnalyser && freqData && !audioEl.paused ? freqData[srcIdx] / 255 : 0.04;
      if (val > peakCaps[i]) peakCaps[i] = val;
      else peakCaps[i] = Math.max(0, peakCaps[i] - 0.014);

      const barH = Math.max(2, val * (h - 10));
      const x = i * (barW + gap);
      const y = h - barH - 2;
      const grad = stageCtx.createLinearGradient(0, h, 0, 0);
      grad.addColorStop(0, "#38D389");
      grad.addColorStop(0.55, "#F0B429");
      grad.addColorStop(1, "#FF5520");
      stageCtx.fillStyle = grad;
      stageCtx.fillRect(x, y, barW, barH);

      // Peak hold cap
      const capY = Math.max(2, h - peakCaps[i] * (h - 10) - 4);
      stageCtx.fillStyle = "rgba(243, 236, 225, 0.85)";
      stageCtx.fillRect(x, capY, barW, 2);
    }
  }

  function drawScopeFrame() {
    const { w, h } = resizeStageCanvas();
    stageCtx.clearRect(0, 0, w, h);
    $("stageOverlayMsg").classList.add("hidden");

    const cx = w / 2;
    const cy = h / 2;
    const rad = Math.min(w, h) * 0.44;

    // Reticle crosshairs
    stageCtx.strokeStyle = "rgba(243, 236, 225, 0.09)";
    stageCtx.lineWidth = 1;
    stageCtx.beginPath();
    stageCtx.moveTo(cx - rad, cy);
    stageCtx.lineTo(cx + rad, cy);
    stageCtx.moveTo(cx, cy - rad);
    stageCtx.lineTo(cx, cy + rad);
    stageCtx.stroke();

    stageCtx.beginPath();
    stageCtx.arc(cx, cy, rad, 0, Math.PI * 2);
    stageCtx.stroke();

    if (!analyserL || !analyserR || !timeDataL || !timeDataR || audioEl.paused) {
      stageCtx.fillStyle = "rgba(243, 236, 225, 0.35)";
      stageCtx.font = "13px Space Grotesk, sans-serif";
      stageCtx.textAlign = "center";
      stageCtx.fillText("Play a stereo track to view L/R phase scope", cx, cy + 4);
      return;
    }

    // Lissajous phase trace
    stageCtx.beginPath();
    stageCtx.strokeStyle = "#38D389";
    stageCtx.lineWidth = 1.6;
    for (let i = 0; i < timeDataL.length; i++) {
      const l = (timeDataL[i] - 128) / 128;
      const r = (timeDataR[i] - 128) / 128;
      // Rotate 45 deg so mono is vertical and stereo side is horizontal
      const x = cx + (r - l) * rad * 1.1;
      const y = cy - (r + l) * rad * 0.72;
      if (i === 0) stageCtx.moveTo(x, y);
      else stageCtx.lineTo(x, y);
    }
    stageCtx.stroke();
  }

  function renderLoop() {
    updateVuAndAmbient();
    if (vizMode === "waveform") drawWaveformFrame();
    else if (vizMode === "spectrum") drawSpectrumFrame();
    else drawScopeFrame();
    rafId = requestAnimationFrame(renderLoop);
  }

  document.querySelectorAll(".viz-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      vizMode = btn.dataset.viz;
      document.querySelectorAll(".viz-opt").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  // Waveform Decoding (instant server-side NumPy peaks with Web Audio fallback)
  async function decodeWaveform(url) {
    try {
      const pr = await fetch(`${url}/peaks?bars=128`);
      if (pr.ok) {
        const data = await pr.json();
        if (Array.isArray(data.peaks) && data.peaks.length) {
          wavePeaks = data.peaks;
          return;
        }
      }
    } catch {}
    try {
      const res = await fetch(url);
      const buf = await res.arrayBuffer();
      const ac = new (window.AudioContext || window.webkitAudioContext)();
      const decoded = await ac.decodeAudioData(buf);
      const chL = decoded.getChannelData(0);
      const chR = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : chL;
      const count = 128;
      const step = Math.max(1, Math.floor(chL.length / count));
      const peaks = [];
      let maxP = 0.001;
      for (let i = 0; i < count; i++) {
        let peak = 0;
        const start = i * step;
        const end = Math.min(chL.length, start + step);
        const stride = Math.max(1, Math.floor(step / 90));
        for (let j = start; j < end; j += stride) {
          const v = Math.max(Math.abs(chL[j]), Math.abs(chR[j]));
          if (v > peak) peak = v;
        }
        peaks.push(peak);
        if (peak > maxP) maxP = peak;
      }
      wavePeaks = peaks.map((p) => p / maxP);
      ac.close();
    } catch {
      wavePeaks = [];
    }
  }

  // A-B Loop markers
  function updateAbVisuals() {
    const dur = audioEl.duration || currentTrack?.duration_sec || 0;
    const mA = $("abMarkerA");
    const mB = $("abMarkerB");
    const reg = $("abRegion");
    const btn = $("abBtn");

    if (abState.stage === 0 || dur <= 0) {
      mA.classList.add("hidden");
      mB.classList.add("hidden");
      reg.classList.add("hidden");
      btn.classList.remove("active");
      btn.textContent = "A-B";
      return;
    }
    if (abState.a !== null) {
      mA.style.left = `${(abState.a / dur) * 100}%`;
      mA.classList.remove("hidden");
    }
    if (abState.stage === 1) {
      mB.classList.add("hidden");
      reg.classList.add("hidden");
      btn.classList.add("active");
      btn.textContent = "Set B";
    } else if (abState.stage === 2 && abState.b !== null) {
      mB.style.left = `${(abState.b / dur) * 100}%`;
      mB.classList.remove("hidden");
      reg.style.left = `${(abState.a / dur) * 100}%`;
      reg.style.width = `${((abState.b - abState.a) / dur) * 100}%`;
      reg.classList.remove("hidden");
      btn.classList.add("active");
      btn.textContent = "Clear A-B";
    }
  }

  $("abBtn").addEventListener("click", () => {
    const dur = audioEl.duration || currentTrack?.duration_sec || 0;
    if (!dur) return;
    if (abState.stage === 0) {
      abState = { stage: 1, a: audioEl.currentTime, b: null };
      toast("Loop point A set at " + fmtTime(abState.a));
    } else if (abState.stage === 1) {
      const b = audioEl.currentTime;
      if (b <= abState.a + 0.5) {
        toast("Move playhead past A to set B");
        return;
      }
      abState = { stage: 2, a: abState.a, b };
      toast(`Looping ${fmtTime(abState.a)} to ${fmtTime(abState.b)}`);
    } else {
      abState = { stage: 0, a: null, b: null };
      toast("A-B loop cleared");
    }
    updateAbVisuals();
  });

  // Load Track into Master Deck
  function loadTrack(item, autoplay = false, isPreview = false) {
    currentTrack = item;
    isLivePreviewing = isPreview;
    abState = { stage: 0, a: null, b: null };
    updateAbVisuals();

    $("playerTitle").textContent = item.title || item.filename || "Track";
    $("playerSub").textContent = item.style_prompt || "";
    $("playPauseBtn").disabled = false;
    $("skipBackBtn").disabled = false;
    $("skipFwdBtn").disabled = false;
    $("abBtn").disabled = false;
    $("inspectBtn").disabled = isPreview;
    $("reuseCurrentBtn").disabled = isPreview;

    const favBtn = $("playerFavBtn");
    favBtn.classList.toggle("hidden", isPreview);
    favBtn.textContent = item.favorite ? "★" : "☆";
    favBtn.classList.toggle("active", Boolean(item.favorite));

    const dl = $("downloadCurrentBtn");
    if (isPreview) {
      dl.classList.add("disabled-link");
      dl.href = "#";
    } else {
      dl.href = item.audio_url;
      dl.download = item.filename;
      dl.classList.remove("disabled-link");
    }

    drawCoverArt(deckCover, item.seed ?? 42, item.title);
    audioEl.src = item.audio_url;
    audioEl.volume = Number($("volume").value);
    audioEl.playbackRate = Number($("speedSelect").value);
    $("timecode").textContent = "0:00 / " + fmtTime(item.duration_sec || 0);
    if (!isPreview) decodeWaveform(item.audio_url);
    renderSheet();
    renderRecent();
    if (!$("view-library").classList.contains("hidden")) renderLibrary();

    if (autoplay) {
      ensureAudioGraph();
      audioEl.play().catch(() => {});
    }
  }

  // Track Sheet (Lyrics / ABC Score / Recipe)
  function renderSheet() {
    if (!currentTrack) return;
    $("sheetLyrics").textContent = currentTrack.lyrics || "No lyrics stored.";
    $("sheetAbc").textContent =
      currentTrack.abc_score ||
      "No ABC score recorded for this track. Enable ABC score planning before generating to capture notation.";
    $("downloadAbcBtn").disabled = !currentTrack.abc_score;

    const p = currentTrack.params || {};
    const rows = [
      ["Seed", currentTrack.seed ?? "?"],
      ["Duration", `${currentTrack.duration_sec ?? "?"}s`],
      ["Render time", `${currentTrack.gen_time_sec ?? "?"}s`],
      ["Sample rate", `${currentTrack.sample_rate || 48000} Hz stereo`],
      ["Flow steps", p.inference_timesteps ?? 40],
      ["CFG scale", p.cfg_value ?? 1.5],
      ["Length mode", p.auto_duration ? `Auto (max ${p.max_seconds ?? 400}s)` : `Max ${p.max_seconds ?? "?"}s`],
      ["Min guard", `${p.min_seconds ?? 1.6}s`],
      ["CFG-Zero*", p.use_cfg_zero_star === false ? "Off" : "On"],
      ["APG switch", p.apg_switch_ratio ?? 0.5],
      ["APG eta", p.apg_eta ?? 0.0],
      ["APG momentum", p.apg_momentum ?? -0.5],
      ["ABC planning", p.cot ? "On" : "Off"],
    ];
    $("sheetRecipeGrid").innerHTML = rows
      .map(([k, v]) => `<div class="recipe-kv"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
    $("sheetNotes").value = currentTrack.notes || "";
  }

  $("saveNotesBtn").addEventListener("click", async () => {
    if (!currentTrack || isLivePreviewing) return;
    const notes = $("sheetNotes").value;
    const res = await fetch(`/api/history/${encodeURIComponent(currentTrack.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notes }),
    });
    if (res.ok) {
      currentTrack.notes = notes;
      const idx = historyItems.findIndex((it) => it.id === currentTrack.id);
      if (idx >= 0) historyItems[idx].notes = notes;
      toast("Track note saved");
    }
  });

  $("inspectBtn").addEventListener("click", () => {
    const sheet = $("deckSheet");
    sheet.classList.toggle("hidden");
    $("inspectBtn").classList.toggle("active", !sheet.classList.contains("hidden"));
  });

  document.querySelectorAll(".sheet-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      sheetMode = tab.dataset.sheet;
      document.querySelectorAll(".sheet-tab").forEach((t) => t.classList.toggle("active", t === tab));
      $("sheetLyrics").classList.toggle("hidden", sheetMode !== "lyrics");
      $("sheetAbc").classList.toggle("hidden", sheetMode !== "abc");
      $("sheetRecipe").classList.toggle("hidden", sheetMode !== "recipe");
    });
  });

  function downloadText(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  $("copySheetBtn").addEventListener("click", async () => {
    if (!currentTrack) return;
    const text =
      sheetMode === "abc"
        ? currentTrack.abc_score || ""
        : sheetMode === "recipe"
        ? `${currentTrack.style_prompt}\n\n${currentTrack.lyrics}`
        : currentTrack.lyrics || "";
    try {
      await navigator.clipboard.writeText(text);
      toast("Copied to clipboard");
    } catch {
      toast("Clipboard blocked");
    }
  });

  $("downloadLyricsBtn").addEventListener("click", () => {
    if (!currentTrack) return;
    const base = (currentTrack.title || "groova_track").replace(/[^a-z0-9_-]+/gi, "_");
    downloadText(`${base}_lyrics.txt`, `${currentTrack.title}\n\nStyle:\n${currentTrack.style_prompt}\n\nLyrics:\n${currentTrack.lyrics}`);
  });

  $("downloadAbcBtn").addEventListener("click", () => {
    if (!currentTrack?.abc_score) return;
    const base = (currentTrack.title || "groova_track").replace(/[^a-z0-9_-]+/gi, "_");
    downloadText(`${base}.abc`, currentTrack.abc_score);
  });

  // Transport bindings
  function togglePlay() {
    if (!audioEl.src) return;
    ensureAudioGraph();
    if (audioEl.paused) audioEl.play().catch(() => {});
    else audioEl.pause();
  }

  $("playPauseBtn").addEventListener("click", togglePlay);
  $("skipBackBtn").addEventListener("click", () => {
    audioEl.currentTime = Math.max(0, audioEl.currentTime - 10);
  });
  $("skipFwdBtn").addEventListener("click", () => {
    if (audioEl.duration) audioEl.currentTime = Math.min(audioEl.duration, audioEl.currentTime + 10);
  });
  $("loopBtn").addEventListener("click", () => {
    audioEl.loop = !audioEl.loop;
    $("loopBtn").classList.toggle("active", audioEl.loop);
  });
  $("speedSelect").addEventListener("change", () => {
    audioEl.playbackRate = Number($("speedSelect").value);
  });
  $("volume").addEventListener("input", () => {
    audioEl.volume = Number($("volume").value);
    audioEl.muted = false;
    $("muteBtn").classList.remove("active");
  });
  $("muteBtn").addEventListener("click", () => {
    audioEl.muted = !audioEl.muted;
    $("muteBtn").classList.toggle("active", audioEl.muted);
  });

  audioEl.addEventListener("play", () => {
    $("playIcon").classList.add("hidden");
    $("pauseIcon").classList.remove("hidden");
    $("sleeveWrap").classList.add("playing");
  });
  audioEl.addEventListener("pause", () => {
    $("playIcon").classList.remove("hidden");
    $("pauseIcon").classList.add("hidden");
    $("sleeveWrap").classList.remove("playing");
  });
  audioEl.addEventListener("ended", () => {
    $("playIcon").classList.remove("hidden");
    $("pauseIcon").classList.add("hidden");
    $("sleeveWrap").classList.remove("playing");
  });
  audioEl.addEventListener("timeupdate", () => {
    const dur = audioEl.duration || currentTrack?.duration_sec || 0;
    if (abState.stage === 2 && abState.b !== null && audioEl.currentTime >= abState.b) {
      audioEl.currentTime = abState.a;
    }
    $("timecode").textContent = `${fmtTime(audioEl.currentTime)} / ${fmtTime(dur)}`;
  });

  // Click / drag seeking on waveform well
  function seekFromPointer(e) {
    if (!audioEl.duration) return;
    const rect = $("scopeWell").getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    audioEl.currentTime = pct * audioEl.duration;
  }
  $("scopeWell").addEventListener("pointerdown", (e) => {
    isDraggingSeek = true;
    seekFromPointer(e);
  });
  window.addEventListener("pointermove", (e) => {
    if (isDraggingSeek) seekFromPointer(e);
  });
  window.addEventListener("pointerup", () => {
    isDraggingSeek = false;
  });

  // Reuse Settings
  function reuseSettings(item, newSeed = false) {
    $("title").value = newSeed ? `${item.title} (Remix)` : item.title || "";
    $("stylePrompt").value = item.style_prompt || "";
    $("lyrics").value = item.lyrics || "";
    if (newSeed) {
      $("seed").value = Math.floor(Math.random() * 2147483647);
      $("autoRandomSeed").checked = false;
    } else if (item.seed !== undefined && item.seed !== null) {
      $("seed").value = item.seed;
      $("autoRandomSeed").checked = false;
    }
    const p = item.params || {};
    $("autoDuration").checked = Boolean(p.auto_duration);
    if (p.max_seconds) $("maxSeconds").value = p.max_seconds;
    if (p.min_seconds !== undefined) $("minSeconds").value = p.min_seconds;
    if (p.inference_timesteps) $("steps").value = p.inference_timesteps;
    if (p.cfg_value) $("cfg").value = p.cfg_value;
    if (p.cot !== undefined) $("cot").checked = Boolean(p.cot);
    if (p.abc_max_tokens) $("abcMaxTokens").value = p.abc_max_tokens;
    if (p.abc_temperature !== undefined) $("abcTemp").value = p.abc_temperature;
    if (p.abc_top_p !== undefined) $("abcTopP").value = p.abc_top_p;
    if (p.use_cfg_zero_star !== undefined) $("cfgZeroStar").checked = Boolean(p.use_cfg_zero_star);
    if (p.apg_switch_ratio !== undefined) $("apgSwitch").value = p.apg_switch_ratio;
    if (p.apg_eta !== undefined) $("apgEta").value = p.apg_eta;
    if (p.apg_momentum !== undefined) $("apgMomentum").value = p.apg_momentum;
    if (p.apg_norm_threshold !== undefined) $("apgNorm").value = p.apg_norm_threshold;
    updateControlReadouts();
    updateArrangement();
    scheduleTokenize();
    switchView("studio");
    window.scrollTo({ top: 0, behavior: "smooth" });
    toast(newSeed ? "Loaded recipe with a fresh seed" : "Loaded full track recipe");
  }

  $("reuseCurrentBtn").addEventListener("click", () => currentTrack && reuseSettings(currentTrack));

  async function toggleFavorite(item) {
    const next = !item.favorite;
    const res = await fetch(`/api/history/${encodeURIComponent(item.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ favorite: next }),
    });
    if (res.ok) {
      item.favorite = next;
      if (currentTrack && currentTrack.id === item.id) {
        currentTrack.favorite = next;
        $("playerFavBtn").textContent = next ? "★" : "☆";
        $("playerFavBtn").classList.toggle("active", next);
      }
      renderRecent();
      if (!$("view-library").classList.contains("hidden")) renderLibrary();
    }
  }
  $("playerFavBtn").addEventListener("click", () => currentTrack && toggleFavorite(currentTrack));

  // Sliders & Profiles
  function updateControlReadouts() {
    const autoDur = $("autoDuration").checked;
    const maxSec = Number($("maxSeconds").value);
    const steps = Number($("steps").value);
    const cot = $("cot").checked;
    const patches = Math.round(maxSec / 0.16);
    const estLen = estimateSongSeconds($("lyrics").value, $("stylePrompt").value);
    const capSec = lastBudget?.effective_max_seconds ?? 400;

    $("manualDurWrap").classList.toggle("hidden", autoDur);
    $("autoDurNote").classList.toggle("hidden", !autoDur);
    if (autoDur) {
      $("autoDurNote").textContent = `Stops naturally after [outro] · est. ${fmtTime(estLen)} (max ${Math.round(capSec)}s)`;
    }

    $("maxSecVal").textContent = `${maxSec}s · ${patches} patches`;
    $("stepsVal").textContent = `${steps} steps`;
    $("cfgVal").textContent = Number($("cfg").value).toFixed(1);
    $("minSecVal").textContent = `${Number($("minSeconds").value).toFixed(1)}s`;
    $("abcMaxVal").textContent = $("abcMaxTokens").value;
    $("abcTempVal").textContent = Number($("abcTemp").value).toFixed(2);
    $("abcTopPVal").textContent = Number($("abcTopP").value).toFixed(2);
    $("apgVal").textContent = Number($("apgSwitch").value).toFixed(2);
    $("apgEtaVal").textContent = Number($("apgEta").value).toFixed(2);
    $("apgMomVal").textContent = Number($("apgMomentum").value).toFixed(2);
    $("apgNormVal").textContent = Number($("apgNorm").value).toFixed(2);
    $("cotExtra").classList.toggle("hidden", !cot);
    $("bAbcWrap").classList.toggle("hidden", !cot);

    // Uses real measured steady-state RT from history when available; otherwise calibrated full-song default
    // (RTX 3090 full 5-min song w/ bf16+cudagraph @ 40 steps measured ~1.85x RT steady-state; eager F32 ~3.25x RT)
    const refSec = autoDur ? Math.min(capSec, estLen) : maxSec;
    const fallbackRt = ["cudagraph", "compile", "sglang"].includes(activeAccelTier) ? 1.85 : 3.25;
    const baseRt = measuredRt40 || fallbackRt;
    const estSec = refSec * baseRt * (steps / 40) + (cot ? 18 : 0);
    $("etaEstimate").textContent = autoDur ? `Est. ${fmtEta(estSec)} (auto)` : `Est. ${fmtEta(estSec)}`;
    scheduleTokenize();
    scheduleSaveDraft();
  }

  [
    "autoDuration",
    "maxSeconds",
    "steps",
    "cfg",
    "minSeconds",
    "abcMaxTokens",
    "abcTemp",
    "abcTopP",
    "apgSwitch",
    "apgEta",
    "apgMomentum",
    "apgNorm",
    "cot",
    "autoRandomSeed",
    "cfgZeroStar",
  ].forEach((id) => $(id).addEventListener("input", updateControlReadouts));

  document.querySelectorAll("[data-profile]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-profile]").forEach((b) => b.classList.toggle("active", b === btn));
      const p = btn.dataset.profile;
      if (p === "draft") {
        $("autoDuration").checked = false;
        $("maxSeconds").value = 45;
        $("steps").value = 20;
        $("cfg").value = 1.5;
        $("cot").checked = false;
      } else if (p === "studio") {
        $("autoDuration").checked = true;
        $("steps").value = 32;
        $("cfg").value = 1.5;
        $("cot").checked = false;
      } else if (p === "master") {
        $("autoDuration").checked = true;
        $("steps").value = 40;
        $("cfg").value = 1.5;
        $("cot").checked = false;
      } else if (p === "score") {
        $("autoDuration").checked = true;
        $("steps").value = 40;
        $("cfg").value = 1.5;
        $("cot").checked = true;
      }
      updateControlReadouts();
    });
  });

  $("randSeedBtn").addEventListener("click", () => {
    $("seed").value = Math.floor(Math.random() * 2147483647);
    $("autoRandomSeed").checked = false;
  });

  // Composition helpers
  $("clearBtn").addEventListener("click", () => {
    $("title").value = "";
    $("stylePrompt").value = "";
    $("lyrics").value = "";
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    updateArrangement();
    scheduleTokenize();
  });

  $("surpriseBtn").addEventListener("click", () => {
    const pick = SURPRISE_RECIPES[Math.floor(Math.random() * SURPRISE_RECIPES.length)];
    $("title").value = pick.title;
    $("stylePrompt").value = pick.style;
    $("lyrics").value = pick.lyrics;
    updateArrangement();
    scheduleTokenize();
    toast(`Loaded idea: ${pick.title}`);
  });

  document.querySelectorAll("#modifierChips .insert-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ta = $("stylePrompt");
      const add = btn.dataset.add;
      ta.value = ta.value.trim()
        ? ta.value.trim().replace(/[,.\s]+$/, "") + add
        : add.replace(/^,\s*/, "");
      ta.focus();
      updateArrangement();
      scheduleTokenize();
    });
  });

  function insertAtCursor(ta, text) {
    const start = ta.selectionStart ?? ta.value.length;
    const end = ta.selectionEnd ?? ta.value.length;
    const prefix = start > 0 && !ta.value.slice(0, start).endsWith("\n") ? "\n\n" : "";
    const ins = prefix + text + "\n";
    ta.value = ta.value.slice(0, start) + ins + ta.value.slice(end);
    ta.selectionStart = ta.selectionEnd = start + ins.length;
    ta.focus();
    updateArrangement();
    scheduleTokenize();
  }

  document.querySelectorAll("#tagChips .insert-item[data-tag]").forEach((btn) => {
    btn.addEventListener("click", () => insertAtCursor($("lyrics"), btn.dataset.tag));
  });

  $("skeletonSelect").addEventListener("change", () => {
    const val = $("skeletonSelect").value;
    if (!val) return;
    $("lyrics").value = SKELETONS[val] || "";
    if (val === "instrumental" && !$("stylePrompt").value.toLowerCase().includes("instrumental")) {
      $("stylePrompt").value = ($("stylePrompt").value.trim() ? $("stylePrompt").value.trim() + ", " : "") + "pure instrumental, no vocals";
    }
    $("skeletonSelect").value = "";
    updateArrangement();
    scheduleTokenize();
  });

  // Arrangement Timeline Parser & Prompt Doctor
  function classifySection(tag) {
    const t = tag.toLowerCase();
    if (t.includes("intro")) return "arr-intro";
    if (t.includes("pre")) return "arr-pre";
    if (t.includes("chorus") || t.includes("refrain") || t.includes("hook")) return "arr-chorus";
    if (t.includes("bridge")) return "arr-bridge";
    if (t.includes("inst") || t.includes("solo")) return "arr-inst";
    if (t.includes("outro") || t.includes("end")) return "arr-outro";
    return "arr-verse";
  }

  function parseSections(text) {
    const lines = text.split("\n");
    const sections = [];
    let curr = null;
    let offset = 0;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const m = line.trim().match(/^\[([^\]]+)\]$/);
      if (m) {
        if (curr) sections.push(curr);
        const raw = m[1].trim();
        const shortLabel = raw.split(/[–—:-]/)[0].trim();
        curr = {
          label: shortLabel.slice(0, 18),
          raw,
          cls: classifySection(raw),
          lines: 0,
          start: offset,
          end: offset + line.length,
        };
      } else if (curr && line.trim()) {
        curr.lines += 1;
        curr.end = offset + line.length;
      }
      offset += line.length + 1;
    }
    if (curr) sections.push(curr);
    return sections;
  }

  function updateArrangement(budget = null) {
    const style = $("stylePrompt").value;
    const lyrics = $("lyrics").value;
    const sections = parseSections(lyrics);
    const strip = $("arrangementStrip");

    if (!sections.length) {
      strip.innerHTML = `<span class="arr-empty">Add section tags like [intro], [verse], [chorus], [outro] to visualize your arrangement.</span>`;
      $("arrSummary").textContent = "No tags detected";
    } else {
      strip.innerHTML = "";
      sections.forEach((sec) => {
        const el = document.createElement("button");
        el.type = "button";
        el.className = `arr-block ${sec.cls}`;
        el.style.flexGrow = String(Math.max(1, sec.lines || 1));
        el.textContent = sec.label;
        el.title = `[${sec.raw}] (${sec.lines} lines) — click to jump`;
        el.addEventListener("click", () => {
          const ta = $("lyrics");
          ta.focus();
          ta.setSelectionRange(sec.start, Math.min(ta.value.length, sec.start + sec.raw.length + 2));
        });
        strip.appendChild(el);
      });
      const totalLines = sections.reduce((acc, s) => acc + s.lines, 0);
      const estLen = estimateSongSeconds(lyrics, style);
      $("arrSummary").textContent = `${sections.length} sections · ${totalLines} lines · ~${fmtTime(estLen)} est`;
    }

    // Prompt Doctor hints
    const issues = [];
    const lowLyrics = lyrics.toLowerCase();
    const lowStyle = style.toLowerCase();
    const isInst = lowLyrics.includes("[instrumental]");
    const autoDur = $("autoDuration").checked;
    if (budget && budget.overflow) {
      issues.push({ cls: "err", msg: `Context budget exceeded (${budget.total} / ${budget.max_length}). Lower duration or ABC token cap.` });
    }
    if (lyrics.trim() && !isInst && !lowLyrics.includes("[outro]") && !lowLyrics.includes("[end]")) {
      issues.push({
        cls: "",
        msg: autoDur
          ? "Auto duration works best with [outro] so the stop predictor ends cleanly."
          : "Tip: add [outro] at the end so the stop predictor closes the song cleanly.",
        fix: "add_outro",
      });
    }
    if (lowStyle.includes("instrumental") && !isInst) {
      issues.push({ cls: "", msg: "Style mentions instrumental — use [instrumental] in lyrics to reduce vocal humming." });
    }
    if (autoDur && isInst) {
      issues.push({ cls: "", msg: "Heads up: pure instrumentals can occasionally loop long in Auto mode. Use Stop and save anytime or set a manual cap." });
    }
    if (!issues.length && style.trim() && lyrics.trim()) {
      issues.push({ cls: "ok", msg: "Prompt structure looks healthy for GroovaMusic Producer." });
    }
    const doctorEl = $("doctorList");
    doctorEl.innerHTML = "";
    issues.forEach((it) => {
      const row = document.createElement("div");
      row.className = `doctor-item ${it.cls}`;
      const span = document.createElement("span");
      span.textContent = it.msg;
      row.appendChild(span);
      if (it.fix === "add_outro") {
        const fixBtn = document.createElement("button");
        fixBtn.type = "button";
        fixBtn.className = "doctor-fix-btn";
        fixBtn.textContent = "Add [outro]";
        fixBtn.addEventListener("click", () => {
          const ta = $("lyrics");
          ta.value = ta.value.trimEnd() + "\n\n[outro]\n";
          updateArrangement();
          updateControlReadouts();
          toast("Added [outro] tag");
        });
        row.appendChild(fixBtn);
      }
      doctorEl.appendChild(row);
    });
  }

  $("title").addEventListener("input", scheduleSaveDraft);
  $("stylePrompt").addEventListener("input", () => {
    updateArrangement();
    updateControlReadouts();
  });
  $("lyrics").addEventListener("input", () => {
    updateArrangement();
    updateControlReadouts();
  });
  $("seed").addEventListener("input", scheduleSaveDraft);

  function scheduleTokenize() {
    clearTimeout(tokenTimer);
    tokenTimer = setTimeout(runTokenize, 260);
    scheduleSaveDraft();
  }

  async function runTokenize() {
    const reqId = ++lastTokenReq;
    const payload = {
      style_prompt: $("stylePrompt").value,
      lyrics: $("lyrics").value,
      auto_duration: $("autoDuration").checked,
      max_seconds: Number($("maxSeconds").value),
      cot: $("cot").checked,
      abc_max_tokens: Number($("abcMaxTokens").value),
    };
    try {
      const res = await fetch("/api/tokenize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok || reqId !== lastTokenReq) return;
      const b = await res.json();
      lastBudget = b;
      const pct = (n) => `${Math.max(0, (n / b.max_length) * 100).toFixed(2)}%`;
      $("bSegStyle").style.width = pct(b.style_tokens);
      $("bSegLyrics").style.width = pct(b.lyrics_tokens);
      $("bSegAbc").style.width = pct(b.abc_reserve);
      $("bSegAudio").style.width = pct(b.audio_patches);

      $("bStyleNum").textContent = b.style_tokens;
      $("bLyricsNum").textContent = b.lyrics_tokens;
      $("bAbcNum").textContent = b.abc_reserve;
      $("bAudioNum").textContent = b.audio_patches;
      const valEl = $("budgetVal");
      valEl.textContent = `${b.total} / ${b.max_length}${b.exact ? "" : " (est)"}`;
      valEl.classList.toggle("overflow", b.overflow);
      if ($("autoDuration").checked) {
        const estLen = estimateSongSeconds($("lyrics").value, $("stylePrompt").value);
        $("autoDurNote").textContent = `Stops naturally after [outro] · est. ${fmtTime(estLen)} (max ${Math.round(b.effective_max_seconds)}s)`;
      }
      updateArrangement(b);
    } catch {}
  }

  // Presets
  async function loadPresets() {
    const res = await fetch("/api/presets");
    const data = await res.json();
    presets = data.presets || [];
    const rail = $("presetChips");
    rail.innerHTML = "";
    presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.innerHTML = `<span>${p.label}</span>${p.bpm ? `<span class="preset-bpm">${p.bpm}</span>` : ""}`;
      btn.title = p.style_prompt;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("title").value = p.label;
        $("stylePrompt").value = p.style_prompt;
        $("lyrics").value = p.lyrics;
        updateArrangement();
        scheduleTokenize();
        toast(`Loaded ${p.label}`);
      });
      rail.appendChild(btn);
    });
    if (!$("stylePrompt").value && presets.length) {
      $("title").value = presets[0].label;
      $("stylePrompt").value = presets[0].style_prompt;
      $("lyrics").value = presets[0].lyrics;
      rail.firstChild?.classList.add("active");
    }
    updateArrangement();
    updateControlReadouts();
  }

  // Generate & Cancel
  $("generateBtn").addEventListener("click", triggerGenerate);

  async function triggerGenerate() {
    const style_prompt = $("stylePrompt").value.trim();
    const lyrics = $("lyrics").value.trim();
    if (!style_prompt || !lyrics) {
      toast("Enter both a style prompt and lyrics first.");
      return;
    }
    const autoRand = $("autoRandomSeed").checked;
    const seedVal = !autoRand && $("seed").value !== "" ? Number($("seed").value) : null;
    const body = {
      title: $("title").value.trim(),
      style_prompt,
      lyrics,
      seed: seedVal,
      auto_duration: $("autoDuration").checked,
      max_seconds: Number($("maxSeconds").value),
      min_seconds: Number($("minSeconds").value),
      inference_timesteps: Number($("steps").value),
      cfg_value: Number($("cfg").value),
      cot: $("cot").checked,
      abc_max_tokens: Number($("abcMaxTokens").value),
      abc_temperature: Number($("abcTemp").value),
      abc_top_p: Number($("abcTopP").value),
      use_cfg_zero_star: $("cfgZeroStar").checked,
      apg_switch_ratio: Number($("apgSwitch").value),
      apg_eta: Number($("apgEta").value),
      apg_momentum: Number($("apgMomentum").value),
      apg_norm_threshold: Number($("apgNorm").value),
    };
    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Request failed" }));
        toast(err.detail || "Could not start generation");
        return;
      }
      const data = await res.json();
      activeJobId = data.job_id;
      $("seed").value = data.seed;
      $("monitorBox").classList.remove("hidden");
      $("monStage").textContent = "Queued";
      $("monMsg").textContent = "Starting generation...";
      toast(`Queued track (seed ${data.seed})`);
      poll();
    } catch (err) {
      toast("Failed to start: " + err.message);
    }
  }

  $("livePreviewBtn").addEventListener("click", () => {
    if (!activeJobState?.has_preview) return;
    loadTrack(
      {
        id: activeJobState.id,
        title: `${activeJobState.title} (Live Preview)`,
        style_prompt: `Streaming ${activeJobState.audio_sec_generated.toFixed(1)}s decoded so far`,
        audio_url: `${activeJobState.preview_url}?t=${Date.now()}`,
        duration_sec: activeJobState.audio_sec_generated,
        seed: activeJobState.seed,
      },
      true,
      true
    );
  });

  $("savePartialBtn").addEventListener("click", async () => {
    const id = activeJobId || activeJobState?.id;
    if (!id) return;
    await fetch(`/api/job/${id}/cancel?keep=true`, { method: "POST" });
    toast("Stopping after current chunk and saving WAV...");
  });

  $("cancelJobBtn").addEventListener("click", async () => {
    const id = activeJobId || activeJobState?.id;
    if (!id) return;
    await fetch(`/api/job/${id}/cancel`, { method: "POST" });
    toast("Cancellation requested...");
  });

  // Recent Takes & Tape Library
  function renderRecent() {
    const list = $("recentList");
    const items = historyItems.slice(0, 4);
    if (!items.length) {
      list.innerHTML = `<div class="empty-state">No tracks yet. Generate your first take!</div>`;
      return;
    }
    list.innerHTML = "";
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "recent-row" + (currentTrack && currentTrack.id === item.id ? " active" : "");
      const thumb = document.createElement("canvas");
      thumb.className = "recent-thumb";
      thumb.width = 84;
      thumb.height = 84;
      drawCoverArt(thumb, item.seed ?? 42, item.title);

      const info = document.createElement("div");
      info.className = "recent-info";
      info.innerHTML = `<div class="recent-title"></div><div class="recent-meta"></div>`;
      info.querySelector(".recent-title").textContent = item.title || item.filename;
      info.querySelector(".recent-meta").textContent = `${fmtTime(item.duration_sec || 0)} · seed ${item.seed ?? "?"}`;

      const fav = document.createElement("button");
      fav.type = "button";
      fav.className = "star-btn" + (item.favorite ? " active" : "");
      fav.textContent = item.favorite ? "★" : "☆";
      fav.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleFavorite(item);
      });

      row.append(thumb, info, fav);
      row.addEventListener("click", () => loadTrack(item, true));
      list.appendChild(row);
    });
  }

  function updateCompareBar() {
    const bar = $("abCompareBar");
    const active = Boolean(compareSlot.a || compareSlot.b);
    bar.classList.toggle("hidden", !active);
    $("compareSlotA").textContent = compareSlot.a ? compareSlot.a.title : "None";
    $("compareSlotB").textContent = compareSlot.b ? compareSlot.b.title : "None";
    $("comparePlayA").disabled = !compareSlot.a;
    $("comparePlayB").disabled = !compareSlot.b;
  }

  $("comparePlayA").addEventListener("click", () => compareSlot.a && loadTrack(compareSlot.a, true));
  $("comparePlayB").addEventListener("click", () => compareSlot.b && loadTrack(compareSlot.b, true));
  $("compareClear").addEventListener("click", () => {
    compareSlot = { a: null, b: null };
    updateCompareBar();
  });

  function renderLibrary() {
    const q = $("libSearch").value.trim().toLowerCase();
    const filtered = historyItems.filter((item) => {
      if (libFilter === "favorites" && !item.favorite) return false;
      if (libFilter === "instrumental" && !(item.lyrics || "").toLowerCase().includes("[instrumental]")) return false;
      if (libFilter === "cot" && !item.abc_score && !item.params?.cot) return false;
      if (!q) return true;
      return (
        (item.title || "").toLowerCase().includes(q) ||
        (item.style_prompt || "").toLowerCase().includes(q) ||
        (item.lyrics || "").toLowerCase().includes(q) ||
        String(item.seed || "").includes(q)
      );
    });

    const grid = $("libraryGrid");
    if (!filtered.length) {
      grid.innerHTML = `<div class="empty-state">No tracks match this filter yet.</div>`;
      return;
    }
    grid.innerHTML = "";
    filtered.forEach((item) => {
      const card = document.createElement("article");
      card.className = "lib-card" + (currentTrack && currentTrack.id === item.id ? " active" : "");

      const top = document.createElement("div");
      top.className = "lib-card-top";
      const cov = document.createElement("canvas");
      cov.className = "lib-cover";
      cov.width = 148;
      cov.height = 148;
      drawCoverArt(cov, item.seed ?? 42, item.title);
      cov.addEventListener("click", () => loadTrack(item, true));

      const info = document.createElement("div");
      info.className = "lib-info";
      const titleEl = document.createElement("h3");
      titleEl.className = "lib-title";
      titleEl.textContent = item.title || item.filename;
      titleEl.title = "Click to play, double-click to rename";
      titleEl.addEventListener("click", () => loadTrack(item, true));
      titleEl.addEventListener("dblclick", async (e) => {
        e.stopPropagation();
        const next = prompt("Rename track:", item.title || "");
        if (!next || !next.trim()) return;
        const res = await fetch(`/api/history/${encodeURIComponent(item.id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: next.trim() }),
        });
        if (res.ok) {
          item.title = next.trim();
          if (currentTrack?.id === item.id) {
            currentTrack.title = item.title;
            $("playerTitle").textContent = item.title;
          }
          renderLibrary();
          renderRecent();
          toast("Renamed track");
        }
      });

      const stats = document.createElement("div");
      stats.className = "lib-stats";
      const steps = item.params?.inference_timesteps ?? 40;
      stats.textContent = `${fmtTime(item.duration_sec || 0)} · ${steps} steps · seed ${item.seed ?? "?"}`;
      info.append(titleEl, stats);

      const fav = document.createElement("button");
      fav.type = "button";
      fav.className = "star-btn" + (item.favorite ? " active" : "");
      fav.textContent = item.favorite ? "★" : "☆";
      fav.addEventListener("click", () => toggleFavorite(item));

      top.append(cov, info, fav);

      const promptP = document.createElement("p");
      promptP.className = "lib-prompt";
      promptP.textContent = item.style_prompt || "";

      const actions = document.createElement("div");
      actions.className = "lib-actions";
      actions.innerHTML = `
        <button type="button" class="quiet-btn act-play">Play</button>
        <button type="button" class="quiet-btn act-reuse">Reuse</button>
        <button type="button" class="quiet-btn act-remix">Remix</button>
        <button type="button" class="quiet-btn act-ab">A/B</button>
        <a class="quiet-btn" download>WAV</a>
        <button type="button" class="quiet-btn danger-text act-del">Delete</button>
      `;
      const dl = actions.querySelector("a");
      dl.href = item.audio_url;
      dl.download = item.filename;
      actions.querySelector(".act-play").addEventListener("click", () => loadTrack(item, true));
      actions.querySelector(".act-reuse").addEventListener("click", () => reuseSettings(item, false));
      actions.querySelector(".act-remix").addEventListener("click", () => reuseSettings(item, true));
      actions.querySelector(".act-ab").addEventListener("click", () => {
        if (!compareSlot.a) compareSlot.a = item;
        else if (!compareSlot.b) compareSlot.b = item;
        else compareSlot = { a: item, b: null };
        updateCompareBar();
        toast("Added to A/B compare bar");
      });
      actions.querySelector(".act-del").addEventListener("click", async () => {
        if (!confirm(`Delete "${item.title || item.filename}" from disk?`)) return;
        await fetch(`/api/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        if (currentTrack?.id === item.id) currentTrack = null;
        await loadHistory();
        toast("Deleted track");
      });

      card.append(top, promptP, actions);
      grid.appendChild(card);
    });
  }

  $("libSearch").addEventListener("input", renderLibrary);
  document.querySelectorAll("#libFilter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      libFilter = btn.dataset.filter;
      document.querySelectorAll("#libFilter .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderLibrary();
    });
  });
  $("refreshHistBtn").addEventListener("click", loadHistory);

  async function loadHistory() {
    const res = await fetch("/api/history");
    const data = await res.json();
    historyItems = data.items || [];
    $("libCountNav").textContent = historyItems.length;
    renderRecent();
    if (!$("view-library").classList.contains("hidden")) renderLibrary();
    if (!currentTrack && historyItems.length) {
      loadTrack(historyItems[0], false);
    }
  }

  // Sound Architect
  function initArchitect() {
    const wrap = $("archInstruments");
    wrap.innerHTML = "";
    ARCH_INSTRUMENTS.forEach((inst) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inst-opt" + (selectedInstruments.has(inst) ? " selected" : "");
      btn.textContent = inst;
      btn.addEventListener("click", () => {
        if (selectedInstruments.has(inst)) selectedInstruments.delete(inst);
        else selectedInstruments.add(inst);
        btn.classList.toggle("selected");
        compileArchitectPrompt();
      });
      wrap.appendChild(btn);
    });

    ["archGenre", "archBpm", "archGroove", "archRoom", "archVoice", "archLang", "archDelivery"].forEach((id) => {
      $(id).addEventListener("input", compileArchitectPrompt);
    });

    document.querySelectorAll("#archVocalMode .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        archVocalMode = btn.dataset.vmode;
        document.querySelectorAll("#archVocalMode .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("archVocalFields").classList.toggle("hidden", archVocalMode === "instrumental");
        compileArchitectPrompt();
      });
    });

    $("tapTempoBtn").addEventListener("click", () => {
      const now = performance.now();
      if (tapTimes.length && now - tapTimes[tapTimes.length - 1] > 2200) tapTimes = [];
      tapTimes.push(now);
      if (tapTimes.length >= 2) {
        const gaps = [];
        for (let i = 1; i < tapTimes.length; i++) gaps.push(tapTimes[i] - tapTimes[i - 1]);
        const avg = gaps.reduce((a, b) => a + b, 0) / gaps.length;
        const bpm = Math.max(60, Math.min(180, Math.round(60000 / avg)));
        $("archBpm").value = bpm;
        compileArchitectPrompt();
      }
      if (tapTimes.length > 6) tapTimes.shift();
    });

    $("archRandomBtn").addEventListener("click", () => {
      const pickSelect = (id) => {
        const sel = $(id);
        sel.selectedIndex = Math.floor(Math.random() * sel.options.length);
      };
      ["archGenre", "archGroove", "archRoom", "archVoice", "archDelivery"].forEach(pickSelect);
      $("archBpm").value = 74 + Math.floor(Math.random() * 64);
      selectedInstruments.clear();
      const shuffled = [...ARCH_INSTRUMENTS].sort(() => Math.random() - 0.5).slice(0, 3 + Math.floor(Math.random() * 2));
      shuffled.forEach((s) => selectedInstruments.add(s));
      document.querySelectorAll(".inst-opt").forEach((b) => b.classList.toggle("selected", selectedInstruments.has(b.textContent)));
      compileArchitectPrompt();
    });

    $("applyArchBtn").addEventListener("click", () => {
      $("stylePrompt").value = $("archOutput").value;
      if (archVocalMode === "instrumental") $("lyrics").value = "[instrumental]";
      switchView("studio");
      updateArrangement();
      scheduleTokenize();
      toast("Compiled prompt sent to Studio");
    });

    $("copyArchBtn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("archOutput").value);
        toast("Copied compiled prompt");
      } catch {
        toast("Clipboard blocked");
      }
    });

    compileArchitectPrompt();
  }

  function compileArchitectPrompt() {
    const genre = $("archGenre").value;
    const bpm = Number($("archBpm").value);
    $("archBpmVal").textContent = `${bpm} BPM`;
    const groove = $("archGroove").value;
    const room = $("archRoom").value;
    const insts = [...selectedInstruments];
    const instText = insts.length
      ? `Featuring ${insts.slice(0, -1).join(", ")}${insts.length > 1 ? " and " : ""}${insts[insts.length - 1]}`
      : "Sparse organic instrumentation";

    if (archVocalMode === "instrumental") {
      $("archOutput").value = `Pure instrumental, no vocals. ${genre} at a steady ${bpm} BPM with a ${groove}. ${instText}. ${room}.`;
    } else {
      const voice = $("archVoice").value;
      const lang = $("archLang").value;
      const delivery = $("archDelivery").value;
      $("archOutput").value = `Constant ${bpm} BPM. ${genre} with a ${groove}. ${instText}. A ${voice} singing in ${lang}, with ${delivery}. Finished with ${room}.`;
    }
  }

  // Status Polling
  async function poll() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const st = await res.json();

      const dot = $("modelDot");
      dot.className = "status-dot " + st.model_status;
      if (st.model_status === "ready") {
        const tier = st.accel?.active_tier || st.attn_backend;
        const newRt = typeof st.measured_rt_40 === "number" ? st.measured_rt_40 : null;
        if (tier !== activeAccelTier || newRt !== measuredRt40) {
          activeAccelTier = tier;
          measuredRt40 = newRt;
          updateControlReadouts();
        }
        $("modelText").textContent = `Ready · ${tier}`;
        const wrap = $("modelStatusWrap");
        if (wrap && st.accel?.notes?.length) {
          wrap.title = `Acceleration: ${tier} | ${st.accel.notes.join(" · ")}`;
        }
      } else if (st.model_status === "error") {
        $("modelText").textContent = "Model load error";
      } else {
        $("modelText").textContent = "Loading model...";
      }

      if (st.vram && st.vram.used_mb !== null) {
        const used = (st.vram.used_mb / 1024).toFixed(1);
        const tot = (st.vram.total_mb / 1024).toFixed(0);
        $("vramText").textContent = `${used} / ${tot} GB VRAM`;
      }

      // Queue readout
      const qLen = st.queue_length || 0;
      $("queueReadout").textContent = `Queue: ${qLen}`;
      $("queueReadout").classList.toggle("hidden", qLen === 0);
      $("queueBox").classList.toggle("hidden", qLen === 0);
      if (qLen > 0 && st.queued_jobs) {
        $("queueList").innerHTML = "";
        st.queued_jobs.forEach((qj) => {
          const el = document.createElement("div");
          el.className = "queue-item";
          el.innerHTML = `<span>${qj.title} (${qj.max_seconds}s)</span>`;
          const rm = document.createElement("button");
          rm.type = "button";
          rm.className = "quiet-btn danger-text";
          rm.textContent = "Remove";
          rm.addEventListener("click", async () => {
            await fetch(`/api/job/${qj.id}/cancel`, { method: "POST" });
            poll();
          });
          el.appendChild(rm);
          $("queueList").appendChild(el);
        });
      }

      // Active job monitor
      if (activeJobId) {
        const jr = await fetch(`/api/job/${activeJobId}`);
        if (jr.ok) {
          const job = await jr.json();
          activeJobState = job;
          updateMonitor(job);
          if (job.status === "completed") {
            activeJobId = null;
            activeJobState = null;
            isLivePreviewing = false;
            document.title = "Ready · Groova Studio";
            playDoneChime();
            await loadHistory();
            if (job.result) loadTrack(job.result, true, false);
            toast(`Track ready (${job.result?.duration_sec}s WAV)`);
            setTimeout(() => $("monitorBox").classList.add("hidden"), 2600);
          } else if (job.status === "failed" || job.status === "cancelled") {
            activeJobId = null;
            activeJobState = null;
            isLivePreviewing = false;
            document.title = "Groova Studio";
            toast(job.status === "cancelled" ? "Generation cancelled" : `Error: ${job.error}`);
            setTimeout(() => $("monitorBox").classList.add("hidden"), 2400);
          }
        }
      } else if (st.current_job) {
        activeJobState = st.current_job;
        updateMonitor(st.current_job);
      } else {
        activeJobState = null;
        $("monitorBox").classList.add("hidden");
        if (document.title !== "Ready · Groova Studio") document.title = "Groova Studio";
      }
    } catch {}
  }

  window.addEventListener("focus", () => {
    if (document.title === "Ready · Groova Studio") document.title = "Groova Studio";
  });

  function updateMonitor(job) {
    $("monitorBox").classList.remove("hidden");
    const stageLabels = {
      queued: "Queued",
      abc: "Planning ABC score",
      synthesizing: "Synthesizing audio",
      saving: "Encoding WAV",
      done: "Complete",
      error: "Error",
      cancelled: "Cancelled",
    };
    $("monStage").textContent = stageLabels[job.stage] || job.status;
    $("monTime").textContent = `${job.elapsed_sec}s elapsed`;
    $("monMsg").textContent = job.message || job.status;
    $("monAudioSec").textContent = job.auto_duration
      ? `${job.audio_sec_generated.toFixed(1)}s decoded (auto)`
      : job.max_seconds >= 390
      ? `${job.audio_sec_generated.toFixed(1)}s decoded (up to ${Math.round(job.max_seconds)}s)`
      : `${job.audio_sec_generated.toFixed(1)}s / ${Math.round(job.max_seconds)}s decoded`;

    if (job.status !== "generating") {
      $("monEta").textContent = "";
    } else if (job.audio_sec_generated < 4.0) {
      $("monEta").textContent = "Starting up...";
    } else if (job.auto_duration) {
      const estLen = estimateSongSeconds($("lyrics").value, $("stylePrompt").value);
      const speedTxt = job.speed_x_rt ? `${job.speed_x_rt.toFixed(2)}x RT` : "";
      if (job.audio_sec_generated < estLen - 4 && job.speed_x_rt) {
        const left = (estLen - job.audio_sec_generated) * job.speed_x_rt;
        $("monEta").textContent = `${speedTxt} · ~${fmtTime(left)} est left`;
      } else {
        $("monEta").textContent = speedTxt ? `${speedTxt} · Wrapping up...` : "Wrapping up...";
      }
    } else if (job.max_seconds >= 390) {
      const estLen = estimateSongSeconds($("lyrics").value, $("stylePrompt").value);
      const speedTxt = job.speed_x_rt ? `${job.speed_x_rt.toFixed(2)}x RT` : "";
      if (job.audio_sec_generated < estLen - 4 && job.speed_x_rt) {
        const left = (estLen - job.audio_sec_generated) * job.speed_x_rt;
        $("monEta").textContent = `${speedTxt} · ~${fmtTime(left)} est left`;
      } else {
        $("monEta").textContent = speedTxt;
      }
    } else if (job.eta_sec !== null) {
      const speedTxt = job.speed_x_rt ? `${job.speed_x_rt.toFixed(2)}x RT · ` : "";
      $("monEta").textContent = `${speedTxt}~${fmtTime(job.eta_sec)} left`;
    } else {
      $("monEta").textContent = job.speed_x_rt ? `${job.speed_x_rt.toFixed(2)}x RT` : "Measuring...";
    }

    if (job.status === "generating") {
      document.title = `${job.audio_sec_generated.toFixed(0)}s · Groova Studio`;
    }

    const useEstBar = job.auto_duration || job.max_seconds >= 390;
    const denom = useEstBar
      ? Math.max(job.audio_sec_generated + 8, estimateSongSeconds($("lyrics").value, $("stylePrompt").value))
      : Math.max(1, job.max_seconds);
    const pct =
      job.status === "completed"
        ? 100
        : Math.min(97, Math.max(5, (job.audio_sec_generated / denom) * 100));
    $("monFill").style.width = `${pct.toFixed(1)}%`;

    $("livePreviewBtn").disabled = !job.has_preview;
    $("savePartialBtn").disabled = !job.has_preview || job.status !== "generating";
    $("cancelJobBtn").disabled = !job.can_cancel;
  }

  // Global Keyboard Shortcuts
  window.addEventListener("keydown", (e) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const typing = tag === "input" || tag === "textarea" || tag === "select";

    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      triggerGenerate();
      return;
    }
    if (typing) return;

    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.key === "ArrowLeft" && audioEl.src) {
      audioEl.currentTime = Math.max(0, audioEl.currentTime - 5);
    } else if (e.key === "ArrowRight" && audioEl.duration) {
      audioEl.currentTime = Math.min(audioEl.duration, audioEl.currentTime + 5);
    } else if (e.key.toLowerCase() === "l") {
      $("loopBtn").click();
    } else if (e.key === "1") {
      switchView("studio");
    } else if (e.key === "2") {
      switchView("architect");
    } else if (e.key === "3") {
      switchView("library");
    }
  });

  // Boot
  const hasDraft = restoreDraft();
  drawCoverArt(deckCover, 42, "Groova Studio");
  updateControlReadouts();
  initArchitect();
  loadPresets();
  loadHistory();
  if (hasDraft) updateArrangement();
  const initialHash = window.location.hash.replace("#", "");
  if (["studio", "architect", "library"].includes(initialHash)) {
    switchView(initialHash);
  }
  poll();
  setInterval(poll, 1400);
  renderLoop();
})();
