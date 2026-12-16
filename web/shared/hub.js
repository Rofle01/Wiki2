/* ==========================================================================
   YABBY // IMPERIAL NEXUS — Fine-Crafted Visual, Audio & UX Engine
   ========================================================================== */

(() => {
  'use strict';

  const STORAGE_KEYS = { theme: 'nexus_theme', sound: 'nexus_sound', oniks: 'nexus_oniks_unlocked' };
  const THEME_PALETTES = {
    yakut: ['#ff445c', '#f5c451', '#ffffff'],
    grena: ['#fb923c', '#facc15', '#ffffff'],
    yesim: ['#2ee59d', '#00f2fe', '#ffffff'],
    safir: ['#3b82f6', '#38bdf8', '#ffffff'],
    ametist: ['#c084fc', '#f472b6', '#ffffff'],
    elmas: ['#e2e8f0', '#7dd3fc', '#ffffff'],
    oniks: ['#f5c451', '#9ca3af', '#ffffff'],
  };

  function setActiveInGroup(selector, activeEl) {
    document.querySelectorAll(selector).forEach((el) => {
      el.classList.toggle('active', el === activeEl);
    });
  }

  // --- 1. Preloader Gate ---
  const preloader = document.getElementById('preloader');
  const hidePreloader = () => {
    if (!preloader) return;
    requestAnimationFrame(() => {
      requestAnimationFrame(() => preloader.classList.add('hidden'));
    });
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', hidePreloader, { once: true });
  } else {
    hidePreloader();
  }

  const SOUND_PROFILES = {
    yakut: { type: 'triangle', base: 440, mult: 1.5, slide: 1.45 },
    grena: { type: 'sawtooth', base: 280, mult: 1.33, slide: 0.72 },
    yesim: { type: 'sine', base: 520, mult: 1.25, slide: 1.65 },
    safir: { type: 'sine', base: 680, mult: 1.5, slide: 1.35 },
    ametist: { type: 'triangle', base: 390, mult: 1.5, slide: 1.25 },
    elmas: { type: 'sine', base: 820, mult: 1.25, slide: 1.5 },
    oniks: { type: 'triangle', base: 210, mult: 1.5, slide: 0.65 },
  };

  // --- 2. Web Audio Synthesizer (Theme-Reactive) ---
  const AudioEngine = {
    enabled: localStorage.getItem(STORAGE_KEYS.sound) !== 'false',
    ctx: null,

    profile() {
      const t = document.documentElement.getAttribute('data-theme') || 'yakut';
      return SOUND_PROFILES[t] || SOUND_PROFILES.yakut;
    },

    ensure() {
      if (!this.ctx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (Ctx) this.ctx = new Ctx();
      }
      if (this.ctx && this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
    },

    tone(freq, duration = 0.09, type = 'sine', gainVal = 0.055, slideTo = null) {
      if (!this.enabled) return;
      this.ensure();
      if (!this.ctx) return;

      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      if (slideTo) osc.frequency.exponentialRampToValueAtTime(Math.max(40, slideTo), now + duration);

      gain.gain.setValueAtTime(gainVal, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + duration);
    },

    click: () => {
      const p = AudioEngine.profile();
      AudioEngine.tone(p.base * 1.1, 0.075, p.type, 0.045, p.base * 1.1 * p.slide);
    },
    launch: () => {
      const p = AudioEngine.profile();
      AudioEngine.tone(p.base, 0.11, p.type, 0.055, p.base * 1.5);
      setTimeout(() => AudioEngine.tone(p.base * p.mult, 0.16, 'sine', 0.048, p.base * 2), 65);
    },
    theme: () => {
      const p = AudioEngine.profile();
      AudioEngine.tone(p.base, 0.16, p.type, 0.048, p.base * p.slide);
      setTimeout(() => AudioEngine.tone(p.base * p.mult, 0.18, 'sine', 0.04), 60);
    },
    hit: (isCrit) => {
      const p = AudioEngine.profile();
      AudioEngine.tone(isCrit ? 220 : 160, 0.09, 'sawtooth', 0.055, 70);
      AudioEngine.tone(p.base * (isCrit ? 2 : 1.3), 0.07, p.type, 0.04, p.base * 0.7);
    },
    shatter: () => {
      AudioEngine.tone(110, 0.32, 'sawtooth', 0.07, 42);
      [523, 659, 784, 1046].forEach((f, i) => {
        setTimeout(() => AudioEngine.tone(f, 0.24, 'triangle', 0.05), 90 + i * 60);
      });
    },
    collect: () => {
      const p = AudioEngine.profile();
      AudioEngine.tone(p.base * 1.35, 0.09, 'sine', 0.05, p.base * 1.9);
      setTimeout(() => AudioEngine.tone(p.base * 2.1, 0.14, 'triangle', 0.04, p.base * 2.5), 45);
    },
  };

  const SVG_SOUND_ON = '<svg class="ui-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>';
  const SVG_SOUND_OFF = '<svg class="ui-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>';

  const soundToggleBtn = document.getElementById('sound-toggle');
  const soundIcon = document.getElementById('sound-icon');
  const soundLabel = document.getElementById('sound-label');

  function syncSoundUI() {
    soundIcon.innerHTML = AudioEngine.enabled ? SVG_SOUND_ON : SVG_SOUND_OFF;
    soundLabel.textContent = AudioEngine.enabled ? 'SES AÇIK' : 'SESSİZ';
    soundToggleBtn.classList.toggle('muted', !AudioEngine.enabled);
  }
  syncSoundUI();

  soundToggleBtn.addEventListener('click', () => {
    AudioEngine.enabled = !AudioEngine.enabled;
    localStorage.setItem(STORAGE_KEYS.sound, String(AudioEngine.enabled));
    syncSoundUI();
    if (AudioEngine.enabled) AudioEngine.click();
  });

  // --- 3. Theme Persistence, Secret Unlock & Sweep Transition ---
  const themeSweepEl = document.getElementById('theme-sweep');
  const oniksDotEl = document.getElementById('oniks-dot');
  let oniksUnlocked = localStorage.getItem(STORAGE_KEYS.oniks) === 'true';
  if (oniksUnlocked && oniksDotEl) oniksDotEl.classList.remove('locked');

  let currentTheme = localStorage.getItem(STORAGE_KEYS.theme) || 'yakut';
  if (!THEME_PALETTES[currentTheme]) {
    currentTheme = 'yakut';
  }

  function triggerThemeSweep() {
    if (!themeSweepEl) return;
    themeSweepEl.classList.remove('active');
    void themeSweepEl.offsetWidth;
    themeSweepEl.classList.add('active');
  }

  function applyTheme(theme, playSfx = false, originEl = null) {
    currentTheme = theme;
    if (playSfx) triggerThemeSweep();
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_KEYS.theme, theme);
    const activeBtn = document.querySelector(`[data-set-theme="${theme}"]`);
    if (activeBtn) setActiveInGroup('[data-set-theme]', activeBtn);
    if (playSfx) {
      AudioEngine.theme();
      if (originEl) {
        const r = originEl.getBoundingClientRect();
        ParticleEngine.spawnBurst(r.left + r.width / 2, r.top + r.height / 2, 16);
      }
    }
  }
  applyTheme(currentTheme, false);

  const themePillsEl = document.querySelector('.theme-pills');
  document.querySelectorAll('[data-set-theme]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const target = btn.dataset.setTheme;
      if (target === currentTheme && themePillsEl) {
        themePillsEl.classList.toggle('pinned');
        AudioEngine.click();
        return;
      }
      applyTheme(target, true, btn);
    });
  });

  // --- 4. Magnetic Cursor & Canvas Particle Engine ---
  const cursorDot = document.getElementById('cursor-dot');
  const cursorRing = document.getElementById('cursor-ring');
  const radialAura = document.getElementById('radial-aura');

  let mouseX = window.innerWidth / 2;
  let mouseY = window.innerHeight / 2;
  let ringX = mouseX;
  let ringY = mouseY;

  window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
    cursorDot.style.transform = `translate3d(${mouseX}px, ${mouseY}px, 0) translate(-50%, -50%)`;
    if (radialAura) {
      radialAura.style.transform = `translate3d(${mouseX}px, ${mouseY}px, 0) translate(-50%, -50%)`;
    }
  });

  document.body.addEventListener('mouseover', (e) => {
    if (e.target.closest('a, button, .model-card, .next-solver-stage')) {
      document.body.classList.add('cursor-hover');
    }
  });
  document.body.addEventListener('mouseout', (e) => {
    if (e.target.closest('a, button, .model-card, .next-solver-stage')) {
      document.body.classList.remove('cursor-hover');
    }
  });

  const bgArtworkEl = document.getElementById('bg-artwork');

  const HUB_AMBIENT_RGB = {
    yakut:   { p: '255, 68, 92',   s: '245, 196, 81' },
    grena:   { p: '251, 146, 60',  s: '245, 158, 11' },
    yesim:   { p: '46, 229, 157',  s: '56, 189, 248' },
    safir:   { p: '59, 130, 246',  s: '103, 232, 249' },
    ametist: { p: '192, 132, 252', s: '244, 114, 182' },
    elmas:   { p: '226, 232, 240', s: '125, 211, 252' },
    oniks:   { p: '245, 196, 81',  s: '156, 163, 175' },
  };

  const hubSpriteField = typeof window.createNexusSpriteField === 'function'
    ? window.createNexusSpriteField({
        sharedBase: 'shared/',
        count: 22,
        getPalette: () => HUB_AMBIENT_RGB[currentTheme] || HUB_AMBIENT_RGB.yakut,
        onCollectSound: () => {
          AudioEngine.collect();
        },
      })
    : null;

  if (hubSpriteField) {
    window.addEventListener('pointerdown', (e) => {
      hubSpriteField.handlePointerDown(e);
    });
  }

  const ParticleEngine = {
    canvas: document.getElementById('bg-canvas'),
    ctx: null,
    bursts: [],
    rafId: null,
    bgX: 0,
    bgY: 0,

    init() {
      this.ctx = this.canvas.getContext('2d');
      this.resize();
      window.addEventListener('resize', () => this.resize());
      document.addEventListener('visibilitychange', () => {
        if (document.hidden && this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = null;
        } else if (!document.hidden && !this.rafId) {
          this.loop();
        }
      });
      this.loop();
    },

    resize() {
      this.canvas.width = window.innerWidth;
      this.canvas.height = window.innerHeight;
    },

    spawnBurst(x, y, count = 16) {
      const palette = THEME_PALETTES[currentTheme] || THEME_PALETTES.yakut;
      for (let i = 0; i < count; i++) {
        const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
        const speed = Math.random() * 4.2 + 1.4;
        this.bursts.push({
          x,
          y,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed,
          size: Math.random() * 2.2 + 1.0,
          life: 1,
          decay: Math.random() * 0.03 + 0.025,
          color: palette[Math.floor(Math.random() * palette.length)],
        });
      }
    },

    loop() {
      ringX += (mouseX - ringX) * 0.16;
      ringY += (mouseY - ringY) * 0.16;
      cursorRing.style.transform = `translate3d(${ringX}px, ${ringY}px, 0) translate(-50%, -50%)`;

      if (bgArtworkEl) {
        const targetX = ((mouseX / Math.max(1, window.innerWidth)) - 0.5) * -22;
        const targetY = ((mouseY / Math.max(1, window.innerHeight)) - 0.5) * -16;
        this.bgX += (targetX - this.bgX) * 0.06;
        this.bgY += (targetY - this.bgY) * 0.06;
        bgArtworkEl.style.transform = `translate3d(${this.bgX}px, ${this.bgY}px, 0) scale(1.04)`;
      }

      const { ctx, canvas } = this;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (hubSpriteField) {
        hubSpriteField.updateAndDraw(ctx, canvas.width, canvas.height, performance.now(), {
          x: mouseX,
          y: mouseY,
          active: true,
        });
      }

      for (let i = this.bursts.length - 1; i >= 0; i--) {
        const b = this.bursts[i];
        b.x += b.vx;
        b.y += b.vy;
        b.vx *= 0.93;
        b.vy *= 0.93;
        b.life -= b.decay;
        if (b.life <= 0) {
          this.bursts.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.size * b.life, 0, Math.PI * 2);
        ctx.fillStyle = b.color;
        ctx.globalAlpha = b.life * 0.85;
        ctx.fill();
      }

      ctx.globalAlpha = 1;
      this.rafId = requestAnimationFrame(() => this.loop());
    },
  };
  ParticleEngine.init();

  // --- 5. Unified 3D Etkinlikler Card & Models Grid (Driven by window.NEXUS_EVENTS) ---
  const EVENTS = Array.isArray(window.NEXUS_EVENTS) ? window.NEXUS_EVENTS : [];
  const featuredEvent = EVENTS.find((ev) => ev.featured) || EVENTS[0] || null;
  const heroPlayLink = document.getElementById('hero-play-link');
  if (heroPlayLink && featuredEvent) {
    heroPlayLink.href = featuredEvent.path;
  }

  const relicStage = document.getElementById('relic-stage');
  const relicGlare = document.getElementById('relic-glare');
  const relicEmblem = document.getElementById('relic-emblem');
  const relicName = document.getElementById('relic-name');
  const relicSub = document.getElementById('relic-sub');
  const relicPlayLink = document.getElementById('relic-play-link');
  const relicSwitcher = document.getElementById('relic-switcher') || document.querySelector('.relic-switcher');
  const modelsGrid = document.getElementById('models-grid') || document.querySelector('.models-grid');

  const RELIC_ORDER = EVENTS.map((ev) => ev.slug);
  const RELIC_DATA = {};
  EVENTS.forEach((ev) => {
    RELIC_DATA[ev.slug] = {
      img: `shared/${ev.icon}`,
      alt: ev.iconAlt || ev.name,
      name: ev.name,
      sub: ev.relicSub,
      href: ev.path,
    };
  });

  if (relicSwitcher && EVENTS.length) {
    relicSwitcher.innerHTML = '';
    EVENTS.forEach((ev, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `relic-pill${ev === featuredEvent || (!featuredEvent && idx === 0) ? ' active' : ''}`;
      btn.dataset.relic = ev.slug;
      btn.textContent = ev.pillLabel;
      relicSwitcher.appendChild(btn);
    });
  }

  if (modelsGrid && EVENTS.length) {
    modelsGrid.innerHTML = '';
    EVENTS.forEach((ev) => {
      const card = document.createElement('div');
      card.className = 'model-card';

      const top = document.createElement('div');
      top.className = 'model-top';

      const img = document.createElement('img');
      img.className = 'hud-chest-img';
      img.src = `shared/${ev.cardImg}`;
      img.alt = ev.name;

      const meta = document.createElement('div');
      const heading = document.createElement('h3');
      heading.textContent = ev.name;
      meta.append(heading);
      top.append(img, meta);

      const desc = document.createElement('p');
      desc.textContent = ev.cardDesc;

      const cta = document.createElement('a');
      cta.href = ev.path;
      cta.className = 'btn-primary launch-solver';
      cta.style.width = '100%';
      cta.style.justifyContent = 'center';
      cta.innerHTML = `<span>${ev.modelTag} →</span>`;

      card.append(top, desc, cta);
      modelsGrid.appendChild(card);
    });
  }

  // --- 5b. Next Solver Kinetic Typography (Wiki2 <-> Metin2 Pure Motion Engine) ---
  (() => {
    const stage = document.getElementById('next-solver-stage');
    const wordEl = document.getElementById('next-solver-word');
    const glyphW = document.getElementById('ns-glyph-w');
    const glyphM = document.getElementById('ns-glyph-m');
    const bodySlot = document.getElementById('ns-body-slot');
    const bodyWiki = document.getElementById('ns-body-wiki');
    const bodyMetin = document.getElementById('ns-body-metin');
    const statusText = document.getElementById('next-solver-text');
    if (!stage || !wordEl || !glyphW || !glyphM || !bodySlot || !bodyWiki || !bodyMetin) return;

    const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    const fineHoverQuery = window.matchMedia('(hover: hover) and (pointer: fine)');

    const WIKI_HOLD_MS = 4800;
    const METIN_HOLD_MS = 1800;
    const MOTION_MS = 820;
    const LOCK_PEAK_MS = 480;

    let mode = 'wiki';
    let angleW = 0;
    let angleM = -180;
    let bodyDeltaPx = 0;
    let pivotDeltaPx = 0;
    let seq = 0;
    let isInView = true;
    let isPageVisible = !document.hidden;
    let shimmerAnim = null;

    const timers = new Set();

    function addTimer(fn, ms) {
      const id = window.setTimeout(() => {
        timers.delete(id);
        fn();
      }, ms);
      timers.add(id);
      return id;
    }

    function clearAllTimers() {
      timers.forEach((id) => window.clearTimeout(id));
      timers.clear();
    }

    function applySpacing() {
      if (mode === 'wiki') {
        const half = bodyDeltaPx * 0.5;
        stage.style.setProperty('--ns-shift-left', `${half.toFixed(2)}px`);
        stage.style.setProperty('--ns-shift-right', `${(-half).toFixed(2)}px`);
      } else {
        const mHug = pivotDeltaPx * 0.42;
        stage.style.setProperty('--ns-shift-left', `${mHug.toFixed(2)}px`);
        stage.style.setProperty('--ns-shift-right', '0px');
      }
    }

    function measureMetrics() {
      const metinW = bodyMetin.getBoundingClientRect().width;
      const wikiW = bodyWiki.getBoundingClientRect().width;
      bodyDeltaPx = Math.max(0, metinW - wikiW);

      const wW = glyphW.getBoundingClientRect().width;
      const mW = glyphM.getBoundingClientRect().width;
      pivotDeltaPx = Math.max(0, wW - mW);

      applySpacing();
    }

    function triggerStatusShimmer() {
      if (!statusText || reducedMotionQuery.matches || typeof statusText.animate !== 'function') return;
      if (shimmerAnim) shimmerAnim.cancel();
      shimmerAnim = statusText.animate(
        [
          { backgroundPosition: '100% 0' },
          { backgroundPosition: '0% 0' },
        ],
        { duration: 1450, easing: 'cubic-bezier(0.25, 0.1, 0.25, 1)', fill: 'none' }
      );
    }

    function canAutoRun() {
      return isInView && isPageVisible && !reducedMotionQuery.matches;
    }

    function scheduleNext(delayMs) {
      if (!canAutoRun()) return;
      addTimer(() => {
        if (!canAutoRun()) return;
        flipTo(mode === 'wiki' ? 'metin' : 'wiki');
      }, delayMs);
    }

    function flipTo(nextMode, immediate = false) {
      const mySeq = ++seq;
      clearAllTimers();
      stage.classList.remove('is-lock-peak');

      mode = nextMode;
      if (!immediate) {
        angleW += 180;
        angleM += 180;
      }

      stage.dataset.mode = mode;
      stage.setAttribute('aria-label', mode === 'wiki' ? 'Wiki2' : 'Metin2');
      stage.style.setProperty('--ns-rot-w', `${angleW}deg`);
      stage.style.setProperty('--ns-rot-m', `${angleM}deg`);
      applySpacing();

      // Subtle lock-in breath & one-shot status sheen when settling back into Wiki2
      if (mode === 'wiki' && !immediate && !reducedMotionQuery.matches) {
        addTimer(() => {
          if (mySeq !== seq) return;
          stage.classList.add('is-lock-peak');
          triggerStatusShimmer();
          addTimer(() => {
            if (mySeq !== seq) return;
            stage.classList.remove('is-lock-peak');
          }, LOCK_PEAK_MS);
        }, MOTION_MS - 80);
      }

      const holdMs = mode === 'wiki' ? WIKI_HOLD_MS : METIN_HOLD_MS;
      scheduleNext((immediate ? 0 : MOTION_MS) + holdMs);
    }

    function handleActivate() {
      AudioEngine.click();
      if (reducedMotionQuery.matches) return;
      flipTo(mode === 'wiki' ? 'metin' : 'wiki', false);
    }

    // Measure once fonts load, then unlock GPU transitions
    function initReady() {
      measureMetrics();
      requestAnimationFrame(() => {
        stage.classList.add('is-ready');
      });
    }

    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(initReady).catch(initReady);
    } else {
      initReady();
    }

    let resizeObs = null;
    if ('ResizeObserver' in window) {
      resizeObs = new ResizeObserver(() => measureMetrics());
      resizeObs.observe(bodySlot);
    } else {
      window.addEventListener('resize', measureMetrics, { passive: true });
    }

    // Lightweight hover spotlight
    stage.addEventListener('pointermove', (e) => {
      if (!fineHoverQuery.matches || e.pointerType === 'touch') return;
      const rect = stage.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const y = ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100;
      stage.style.setProperty('--mx', `${x.toFixed(1)}%`);
      stage.style.setProperty('--my', `${y.toFixed(1)}%`);
      stage.classList.add('is-pointer-active');
    });

    stage.addEventListener('pointerleave', () => {
      stage.classList.remove('is-pointer-active');
    });

    stage.addEventListener('click', (e) => {
      e.stopPropagation();
      handleActivate();
    });

    stage.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handleActivate();
      }
    });

    // Pause cleanly when scrolled out of view or tab hidden
    let viewObs = null;
    if ('IntersectionObserver' in window) {
      viewObs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            isInView = entry.isIntersecting;
            stage.classList.remove('is-lock-peak');
            if (isInView) {
              clearAllTimers();
              scheduleNext(mode === 'wiki' ? WIKI_HOLD_MS : METIN_HOLD_MS);
            } else {
              clearAllTimers();
            }
          });
        },
        { threshold: 0.05 }
      );
      viewObs.observe(stage);
    }

    const onVisibility = () => {
      isPageVisible = !document.hidden;
      stage.classList.remove('is-lock-peak');
      if (isPageVisible) {
        clearAllTimers();
        scheduleNext(mode === 'wiki' ? WIKI_HOLD_MS : METIN_HOLD_MS);
      } else {
        clearAllTimers();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);

    window.addEventListener('pagehide', () => {
      clearAllTimers();
      if (viewObs) viewObs.disconnect();
      if (resizeObs) resizeObs.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
    }, { once: true });

    // Initial calm Wiki2 state
    flipTo('wiki', true);
  })();

  let activeRelicIdx = featuredEvent ? Math.max(0, RELIC_ORDER.indexOf(featuredEvent.slug)) : 0;
  let relicHovering = false;

  function selectRelic(key, withSound = false, animate = true) {
    const data = RELIC_DATA[key];
    if (!data) return;
    activeRelicIdx = RELIC_ORDER.indexOf(key);

    relicEmblem.innerHTML = `<img src="${data.img}" alt="${data.alt}" />`;
    relicName.textContent = data.name;
    relicSub.textContent = data.sub;
    if (relicPlayLink) relicPlayLink.href = data.href;

    if (animate) {
      [relicEmblem, relicName].forEach((el) => {
        el.classList.remove('relic-pop');
        void el.offsetWidth;
        el.classList.add('relic-pop');
      });
    }

    const btn = document.querySelector(`[data-relic="${key}"]`);
    if (btn) setActiveInGroup('[data-relic]', btn);
    if (withSound) AudioEngine.click();
  }

  if (RELIC_ORDER.length) {
    selectRelic(RELIC_ORDER[activeRelicIdx], false, false);
  }

  if (relicStage) {
    relicStage.addEventListener('mouseenter', () => { relicHovering = true; });
    relicStage.addEventListener('mouseleave', () => {
      relicHovering = false;
      relicStage.style.transform = 'rotateX(0deg) rotateY(0deg)';
    });
    relicStage.addEventListener('mousemove', (e) => {
      const rect = relicStage.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width;
      const y = (e.clientY - rect.top) / rect.height;
      relicStage.style.transform = `rotateX(${(0.5 - y) * 18}deg) rotateY(${(x - 0.5) * 18}deg)`;
      relicGlare.style.setProperty('--mx', `${x * 100}%`);
      relicGlare.style.setProperty('--my', `${y * 100}%`);
    });
  }

  document.querySelectorAll('[data-relic]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      selectRelic(btn.dataset.relic, true);
      ParticleEngine.spawnBurst(e.clientX, e.clientY, 14);
    });
  });

  setInterval(() => {
    if (relicHovering || document.hidden || RELIC_ORDER.length < 2) return;
    activeRelicIdx = (activeRelicIdx + 1) % RELIC_ORDER.length;
    selectRelic(RELIC_ORDER[activeRelicIdx], false);
  }, 4500);

  // --- 6. Model Cards Spotlight + Subtle 3D Micro-Tilt ---
  document.querySelectorAll('.model-card').forEach((card) => {
    card.addEventListener('mousemove', (e) => {
      const rect = card.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width;
      const y = (e.clientY - rect.top) / rect.height;
      card.style.setProperty('--cmx', `${x * 100}%`);
      card.style.setProperty('--cmy', `${y * 100}%`);
      card.style.transform = `translateY(-6px) rotateX(${(0.5 - y) * 7}deg) rotateY(${(x - 0.5) * 7}deg)`;
    });
    card.addEventListener('mouseleave', () => {
      card.style.transform = '';
    });
  });

  // Launch feedback on solver buttons
  document.querySelectorAll('.launch-solver, .relic-play-link').forEach((link) => {
    link.addEventListener('click', (e) => {
      AudioEngine.launch();
      ParticleEngine.spawnBurst(e.clientX, e.clientY, 22);
    });
  });

  // --- 7. Scroll Progress Hairline, Reveal & Navbar Scroll Spy ---
  const scrollProgressEl = document.getElementById('scroll-progress');
  const navLinks = document.querySelectorAll('.nav-link');
  const modelsSection = document.getElementById('models');

  window.addEventListener('scroll', () => {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, (window.scrollY / docH) * 100) : 0;
    if (scrollProgressEl) scrollProgressEl.style.width = `${pct}%`;

    if (modelsSection && navLinks.length >= 2) {
      const inModels = modelsSection.getBoundingClientRect().top < window.innerHeight * 0.5;
      navLinks[0].classList.toggle('active', !inModels);
      navLinks[1].classList.toggle('active', inModels);
    }
  }, { passive: true });

  const revealEls = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('visible');
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    revealEls.forEach((el) => obs.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('visible'));
  }

  // --- 8. Subtle Click Shockwave Ring ---
  document.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const ring = document.createElement('div');
    ring.className = 'click-shockwave';
    ring.style.left = `${e.clientX}px`;
    ring.style.top = `${e.clientY}px`;
    document.body.appendChild(ring);
    setTimeout(() => ring.remove(), 540);
  });

  // --- 9. Metin Taşı Easter Egg (5 Hits -> Unlocks Kızıl Ejderha Theme) ---
  const metinOrb = document.getElementById('metin-orb');
  const metinHp = document.getElementById('metin-hp');
  const metinHpFill = document.getElementById('metin-hp-fill');
  const mainEl = document.querySelector('main');
  const MAX_METIN_HP = 5;
  let metinCurrentHp = MAX_METIN_HP;

  function spawnDamageText(x, y, text, isCrit) {
    const el = document.createElement('span');
    el.className = `dmg-float${isCrit ? ' crit' : ''}`;
    el.textContent = text;
    el.style.left = `${x + (Math.random() - 0.5) * 24}px`;
    el.style.top = `${y - 16}px`;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 820);
  }

  if (metinOrb) {
    metinOrb.addEventListener('click', (e) => {
      if (metinCurrentHp <= 0) return;
      metinCurrentHp--;
      const isCrit = Math.random() < 0.45 || metinCurrentHp === 0;
      const dmg = isCrit
        ? `${(24000 + Math.floor(Math.random() * 16000)).toLocaleString('tr-TR')}!`
        : (11000 + Math.floor(Math.random() * 7500)).toLocaleString('tr-TR');

      AudioEngine.hit(isCrit);
      spawnDamageText(e.clientX, e.clientY, dmg, isCrit);

      metinHp.classList.add('visible');
      metinHpFill.style.width = `${(metinCurrentHp / MAX_METIN_HP) * 100}%`;

      metinOrb.classList.remove('hit');
      void metinOrb.offsetWidth;
      metinOrb.classList.add('hit');

      if (metinCurrentHp === 0) {
        metinOrb.classList.add('shattered');
        metinHp.classList.remove('visible');
        AudioEngine.shatter();
        ParticleEngine.spawnBurst(e.clientX, e.clientY, 26);

        if (mainEl) {
          mainEl.classList.remove('screen-tremor');
          void mainEl.offsetWidth;
          mainEl.classList.add('screen-tremor');
        }

        if (!oniksUnlocked && oniksDotEl) {
          oniksUnlocked = true;
          localStorage.setItem(STORAGE_KEYS.oniks, 'true');
          oniksDotEl.classList.remove('locked');
          oniksDotEl.classList.add('unlocked');
        }
        applyTheme('oniks', true, oniksDotEl);

        setTimeout(() => {
          metinCurrentHp = MAX_METIN_HP;
          metinHpFill.style.width = '100%';
          metinHp.classList.remove('visible');
          metinOrb.classList.remove('shattered');
        }, 10000);
      }
    });
  }

  // --- 10. Keyboard Shortcuts (ArrowLeft/Right = Etkinlik, T = Theme, M = Sound) ---
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    const themesOrder = ['yakut', 'grena', 'yesim', 'safir', 'ametist', 'elmas', 'oniks'];
    const key = e.key.toLowerCase();
    if (key === 'm') soundToggleBtn.click();
    else if (key === 't') {
      const next = themesOrder[(themesOrder.indexOf(currentTheme) + 1) % themesOrder.length];
      applyTheme(next, true, document.querySelector(`[data-set-theme="${next}"]`));
    } else if (e.key === 'ArrowRight') {
      selectRelic(RELIC_ORDER[(activeRelicIdx + 1) % RELIC_ORDER.length], true);
    } else if (e.key === 'ArrowLeft') {
      selectRelic(RELIC_ORDER[(activeRelicIdx - 1 + RELIC_ORDER.length) % RELIC_ORDER.length], true);
    }
  });
})();
