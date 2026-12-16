/* ==========================================================================
   YABBY // 倚天2 — Shared Simya Theme & Cosmetic Polish for Solvers
   ========================================================================== */
(() => {
  'use strict';

  const STORAGE_KEY = 'nexus_theme';
  const SOUND_KEY = 'nexus_sound';
  const SOUND_VOL_KEY = 'nexus_sound_vol';
  const STONES = [
    { id: 'yakut', label: 'Ejderha Yakutu', img: 'simya-yakut.png' },
    { id: 'grena', label: 'Ejderha Grenası', img: 'simya-grena.png' },
    { id: 'yesim', label: 'Ejderha Yeşimi', img: 'simya-yesim.png' },
    { id: 'safir', label: 'Ejderha Safiri', img: 'simya-safir.png' },
    { id: 'ametist', label: 'Ejderha Ametisti', img: 'simya-ametist.png' },
    { id: 'elmas', label: 'Ejderha Elması', img: 'simya-elmas.png' },
    { id: 'oniks', label: 'Ejderha Oniksi', img: 'simya-oniks.png' },
  ];

  const SOUND_PROFILES = {
    yakut: { type: 'triangle', base: 440, mult: 1.5, slide: 1.45, color: '#ff445c' },
    grena: { type: 'sawtooth', base: 280, mult: 1.33, slide: 0.72, color: '#fb923c' },
    yesim: { type: 'sine', base: 520, mult: 1.25, slide: 1.65, color: '#2ee59d' },
    safir: { type: 'sine', base: 680, mult: 1.5, slide: 1.35, color: '#3b82f6' },
    ametist: { type: 'triangle', base: 390, mult: 1.5, slide: 1.25, color: '#c084fc' },
    elmas: { type: 'sine', base: 820, mult: 1.25, slide: 1.5, color: '#e2e8f0' },
    oniks: { type: 'triangle', base: 210, mult: 1.5, slide: 0.65, color: '#f5c451' },
  };

  let audioCtx = null;
  function getProfile() {
    const t = document.documentElement.getAttribute('data-theme') || 'yakut';
    return SOUND_PROFILES[t] || SOUND_PROFILES.yakut;
  }

  function tone(freq, dur = 0.08, type = 'sine', vol = 0.045, slideTo = null) {
    if (localStorage.getItem(SOUND_KEY) === 'false') return;
    const savedVol = Number(localStorage.getItem(SOUND_VOL_KEY) ?? 60);
    if (savedVol <= 0) return;
    const scaledVol = vol * (savedVol / 60);
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (slideTo) osc.frequency.exponentialRampToValueAtTime(Math.max(40, slideTo), now + dur);
    gain.gain.setValueAtTime(scaledVol, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + dur);
  }

  const playChime = () => {
    const p = getProfile();
    tone(p.base, 0.14, p.type, 0.045, p.base * p.slide);
    setTimeout(() => tone(p.base * p.mult, 0.18, 'sine', 0.04), 60);
  };
  const sfxFlip = () => {
    const p = getProfile();
    tone(p.base * 1.1, 0.075, p.type, 0.048, p.base * 1.1 * p.slide);
  };
  const sfxApply = () => {
    const p = getProfile();
    tone(p.base, 0.09, p.type, 0.05, p.base * 1.25);
    setTimeout(() => tone(p.base * p.mult, 0.13, 'sine', 0.045, p.base * 2), 55);
  };
  const sfxTick = () => {
    const p = getProfile();
    tone(p.base * 0.8, 0.055, 'sine', 0.038, p.base * 0.65);
  };
  const sfxCollect = () => {
    const p = getProfile();
    tone(p.base * 1.35, 0.09, 'sine', 0.05, p.base * 1.9);
    setTimeout(() => tone(p.base * 2.1, 0.14, 'triangle', 0.04, p.base * 2.5), 45);
  };

  const scriptEl = document.currentScript;
  const sharedBase = scriptEl ? new URL('.', scriptEl.src).href : '../../shared/';
  const siteRoot = new URL('../', sharedBase).href;
  document.documentElement.style.setProperty('--nexus-bg-url', `url("${sharedBase}assets/bg-sanctuary.webp")`);

  const EVENTS = Array.isArray(window.NEXUS_EVENTS) ? window.NEXUS_EVENTS : [];
  function resolveActiveEvent() {
    const bodySlug = document.body ? document.body.dataset.event : '';
    if (bodySlug) {
      const matched = typeof window.getNexusEvent === 'function'
        ? window.getNexusEvent(bodySlug)
        : EVENTS.find((ev) => ev.slug === bodySlug);
      if (matched) return matched;
    }
    const pathname = (window.location.pathname || '').toLowerCase();
    return EVENTS.find((ev) => pathname.includes(`/${ev.slug}/`) || pathname.endsWith(`/${ev.slug}`)) || null;
  }
  const activeEvent = resolveActiveEvent();

  // Record native volume control BEFORE injecting nexus-vol-pill (fixes dead SFX bug)
  const hasNativeVol = Boolean(document.querySelector('.vol-pill'));

  const bg = document.createElement('div');
  bg.className = 'nexus-bg-atmosphere';
  bg.innerHTML = '<div class="nexus-bg-artwork" id="nexus-bg-art"></div><div class="nexus-bg-vignette"></div><div class="nexus-bg-aurora nexus-bg-aurora-1"></div><div class="nexus-bg-aurora nexus-bg-aurora-2"></div>';
  document.body.prepend(bg);

  const sweep = document.createElement('div');
  sweep.className = 'nexus-theme-sweep';
  document.body.prepend(sweep);

  const topbar = document.querySelector('.topbar');
  if (topbar) {
    const backLink = document.createElement('a');
    backLink.className = 'nexus-hub-back';
    backLink.href = siteRoot;
    backLink.innerHTML = '<span class="nexus-seal">倚天</span><span>← Ana Sayfa</span>';

    const logoGroup = topbar.querySelector('.logo-group');
    if (logoGroup) logoGroup.prepend(backLink);

    // Dynamically populate .hub-switch from window.NEXUS_EVENTS (Single Source of Truth)
    const hubSwitch = topbar.querySelector('.hub-switch');
    if (hubSwitch && EVENTS.length) {
      hubSwitch.innerHTML = '';
      EVENTS.forEach((ev) => {
        const pill = document.createElement('a');
        const isActive = Boolean(activeEvent && activeEvent.slug === ev.slug);
        pill.className = `hub-pill${isActive ? ' active' : ''}`;
        pill.href = new URL(ev.path, siteRoot).href;
        pill.dataset.event = ev.slug;
        const img = document.createElement('img');
        img.className = 'nexus-tab-icon';
        img.src = `${sharedBase}${ev.icon}`;
        img.alt = '';
        const span = document.createElement('span');
        span.textContent = ev.shortLabel;
        pill.append(img, span);
        hubSwitch.appendChild(pill);
      });
    }

    const pills = document.createElement('div');
    pills.className = 'nexus-theme-pills';
    STONES.forEach((s) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nexus-theme-dot';
      btn.dataset.setTheme = s.id;
      btn.dataset.tooltip = s.label;
      btn.setAttribute('aria-label', s.label);
      btn.innerHTML = `<img src="${sharedBase}assets/wiki/${s.img}" alt="${s.label}" />`;
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const cur = document.documentElement.getAttribute('data-theme') || 'yakut';
        if (s.id === cur) {
          pills.classList.toggle('pinned');
          sfxTick();
          return;
        }
        applyTheme(s.id, true);
      });
      pills.appendChild(btn);
    });
    topbar.appendChild(pills);

    // Add Balık-style sliding volume pill on solvers without native .vol-pill
    if (!hasNativeVol) {
      const SVG_ON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>';
      const SVG_OFF = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>';
      const pill = document.createElement('div');
      pill.className = 'vol-pill nexus-vol-pill';
      pill.title = 'Ses Seviyesi (0–100)';

      const sBtn = document.createElement('button');
      sBtn.type = 'button';
      sBtn.className = 'vol-btn nexus-vol-btn';

      const slider = document.createElement('input');
      slider.type = 'range';
      slider.className = 'vol-slider';
      slider.min = '0';
      slider.max = '100';

      let lastNonZero = Number(localStorage.getItem(SOUND_VOL_KEY) ?? 60) || 60;
      const syncVolUI = () => {
        const isMuted = localStorage.getItem(SOUND_KEY) === 'false';
        const curVol = isMuted ? 0 : (Number(localStorage.getItem(SOUND_VOL_KEY) ?? 60) || 60);
        slider.value = String(curVol);
        sBtn.innerHTML = (isMuted || curVol === 0) ? SVG_OFF : SVG_ON;
        pill.classList.toggle('muted', isMuted || curVol === 0);
      };
      syncVolUI();

      sBtn.addEventListener('click', () => {
        const isMuted = localStorage.getItem(SOUND_KEY) === 'false';
        if (isMuted) {
          localStorage.setItem(SOUND_KEY, 'true');
          localStorage.setItem(SOUND_VOL_KEY, String(lastNonZero || 60));
          syncVolUI();
          sfxApply();
        } else {
          const cur = Number(slider.value) || 60;
          if (cur > 0) lastNonZero = cur;
          localStorage.setItem(SOUND_KEY, 'false');
          syncVolUI();
        }
      });

      slider.addEventListener('input', () => {
        const v = Number(slider.value);
        if (v > 0) {
          lastNonZero = v;
          localStorage.setItem(SOUND_VOL_KEY, String(v));
          localStorage.setItem(SOUND_KEY, 'true');
        } else {
          localStorage.setItem(SOUND_KEY, 'false');
        }
        syncVolUI();
      });

      pill.appendChild(sBtn);
      pill.appendChild(slider);
      const navRight = topbar.querySelector('.nav-right');
      if (navRight) navRight.appendChild(pill);
    }
  }

  function applyTheme(theme, animate = false) {
    const valid = STONES.some((s) => s.id === theme) ? theme : 'yakut';
    if (animate) {
      sweep.classList.remove('active');
      void sweep.offsetWidth;
      sweep.classList.add('active');
      playChime();
    }
    document.documentElement.setAttribute('data-theme', valid);
    localStorage.setItem(STORAGE_KEY, valid);
    document.querySelectorAll('.nexus-theme-dot').forEach((d) => {
      d.classList.toggle('active', d.dataset.setTheme === valid);
    });
  }

  applyTheme(localStorage.getItem(STORAGE_KEY) || 'yakut', false);

  // Subtle Mouse Parallax
  const artEl = document.getElementById('nexus-bg-art');
  window.addEventListener('mousemove', (e) => {
    if (!artEl) return;
    const tx = ((e.clientX / Math.max(1, window.innerWidth)) - 0.5) * -18;
    const ty = ((e.clientY / Math.max(1, window.innerHeight)) - 0.5) * -14;
    artEl.style.transform = `translate3d(${tx}px, ${ty}px, 0) scale(1.04)`;
  }, { passive: true });

  // Subtle Click Shockwave
  document.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const ring = document.createElement('div');
    ring.className = 'nexus-shockwave';
    ring.style.left = `${e.clientX}px`;
    ring.style.top = `${e.clientY}px`;
    document.body.appendChild(ring);
    setTimeout(() => ring.remove(), 520);
  });

  function shootBeam(container, color) {
    if (!container) return;
    if (color) container.style.setProperty('--beam-color', color);
    else container.style.removeProperty('--beam-color');
    const beam = document.createElement('div');
    beam.className = 'nexus-beam-layer';
    container.appendChild(beam);
    setTimeout(() => beam.remove(), 750);
  }

  function sfxCelebration() {
    const p = getProfile();
    tone(p.base, 0.11, p.type, 0.05, p.base * 1.25);
    setTimeout(() => tone(p.base * 1.25, 0.12, 'sine', 0.05), 75);
    setTimeout(() => tone(p.base * 1.5, 0.18, 'sine', 0.055), 150);
  }

  let prevBingoCount = 0;
  let prevOkeyScore = 0;
  let lastComboColor = null;
  let lastComboFxAt = 0;

  function triggerOkeyComboFX(color) {
    const now = performance.now();
    if (now - lastComboFxAt < 250) return;
    lastComboFxAt = now;
    const comboTray = document.querySelector('.combo-tray');
    if (!comboTray) return;
    const fxColor = color || getProfile().color;
    comboTray.style.setProperty('--beam-color', fxColor);
    comboTray.classList.remove('nexus-combo-glow');
    void comboTray.offsetWidth;
    comboTray.classList.add('nexus-combo-glow');
    shootBeam(comboTray, fxColor);
    sfxCelebration();
  }

  // Capture Okey combo tile color right before #btnPlayCombo clears the slots
  document.addEventListener('click', (e) => {
    const comboBtn = e.target.closest('#btnPlayCombo');
    if (comboBtn && !comboBtn.disabled) {
      const tiles = document.querySelectorAll('.combo-slots .tile, .hand-row .tile.selected');
      if (tiles.length) {
        const first = tiles[0];
        if (first.classList.contains('c0')) lastComboColor = 'rgba(244, 63, 94, 0.65)';
        else if (first.classList.contains('c1')) lastComboColor = 'rgba(59, 130, 246, 0.65)';
        else if (first.classList.contains('c2')) lastComboColor = 'rgba(251, 191, 36, 0.65)';
        else lastComboColor = null;
      }
      triggerOkeyComboFX(lastComboColor);
    }
  }, true);

  // Cosmetic-only DOM Polish (never touches game logic)
  let polishing = false;
  function polishUI() {
    if (polishing) return;
    polishing = true;
    try {
      // Replace 👑 K emoji with official Wiki King card sprite
      document.querySelectorAll('.cell-val').forEach((el) => {
        if (el.textContent.includes('👑') && !el.querySelector('img')) {
          el.innerHTML = `<img class="nexus-king-sprite" src="${sharedBase}assets/wiki/king-card-k.png" alt="K" />`;
        }
      });

      // Clean redundant coordinates from #recMain: "C4 (Satır 3, Sütun 4)" -> "C4"
      const recMain = document.getElementById('recMain');
      if (recMain && recMain.textContent.includes('(Satır')) {
        recMain.textContent = recMain.textContent.replace(/\s*\(Satır[^)]*\)/g, '');
      }

      // Clean daily strip calendar emoji
      const dailyStrip = document.getElementById('dailyStrip');
      if (dailyStrip) {
        const firstSpan = dailyStrip.querySelector('span');
        if (firstSpan && firstSpan.innerHTML.includes('📅')) {
          firstSpan.innerHTML = firstSpan.innerHTML.replace('📅 ', '');
        }
      }

      // Hide debug MS timer spans (e.g., "13.3 MS", "3.20 MS")
      document.querySelectorAll('.moves-wrap span, .section-lbl span, .card span').forEach((el) => {
        if (el.childNodes.length === 1 && el.childNodes[0].nodeType === 3) {
          if (/^\d+(\.\d+)?\s*ms$/i.test(el.textContent.trim())) {
            el.style.display = 'none';
          }
        }
      });

      // Global-clock phase synchronization (set ONCE per element so CSS timeline never jumps)
      const nowMs = performance.now();
      const pulsePhase = `-${(nowMs % 2600).toFixed(0)}ms`;
      document.querySelectorAll('.ctk-board .cell.bingo-cell, .combo-slots .tile, .hand-row .tile.hint-combo').forEach((el) => {
        if (!el.dataset.nexusSynced) {
          el.dataset.nexusSynced = '1';
          el.style.setProperty('--sync-phase', pulsePhase);
        }
      });

      // Full-Board Celebration Glow & Beam When Game Ends (#doneBanner.show)
      const doneBanner = document.getElementById('doneBanner');
      if (doneBanner) {
        const isDone = doneBanner.classList.contains('show');
        const mainCard = doneBanner.closest('.card');
        if (mainCard) {
          const wasWon = mainCard.classList.contains('nexus-game-won');
          mainCard.classList.toggle('nexus-game-won', isDone);
          if (isDone && !wasWon) {
            shootBeam(document.getElementById('boardGrid') || mainCard, null);
            spawnWinSparkles();
            setTimeout(spawnWinSparkles, 260);
            sfxCelebration();
          }
        }
      }

      // Reactive Bingo Beam Sweep + Synchronized Surge (Kralı Yakala)
      const bingoEl = document.getElementById('bingoSummary');
      if (bingoEl) {
        const m = bingoEl.textContent.match(/(\d+)\s*\/\s*12/);
        const count = m ? Number(m[1]) : 0;
        if (count > prevBingoCount) {
          shootBeam(document.getElementById('boardGrid'), null);
          document.querySelectorAll('.ctk-board .cell.bingo-cell').forEach((c) => {
            c.classList.remove('nexus-sync-surge');
            void c.offsetWidth;
            c.classList.add('nexus-sync-surge');
          });
          sfxCelebration();
        }
        prevBingoCount = count;
      }

      // Reactive Okey Combo Beam & Glow (triggers on any score increase)
      const comboTray = document.querySelector('.combo-tray');
      const scoreEl = document.getElementById('statScore');
      if (comboTray && scoreEl) {
        const score = Number(scoreEl.textContent.trim()) || 0;
        if (score > prevOkeyScore) {
          triggerOkeyComboFX(lastComboColor);
        }
        prevOkeyScore = score;
      }

      // Live Chest Sprite & Gold Aura in Okey / Kralı Yakala
      const tierEl = document.getElementById('statTier');
      if (tierEl) {
        const txt = tierEl.textContent.trim();
        let chestImg = null;
        if (txt.includes('Altın')) chestImg = 'chest-gold.png';
        else if (txt.includes('Gümüş')) chestImg = 'chest-silver.png';
        else if (txt.includes('Bronz')) chestImg = 'chest-bronze.png';

        const boardCard = tierEl.closest('.card');
        if (boardCard) boardCard.classList.toggle('nexus-gold-aura', txt.includes('Altın'));

        if (chestImg && !tierEl.querySelector('.nexus-live-chest')) {
          const img = document.createElement('img');
          img.className = 'nexus-live-chest';
          img.src = `${sharedBase}assets/wiki/${chestImg}`;
          img.alt = '';
          tierEl.prepend(img);
        }
      }

      // Kralı Yakala Çözücü Guide on body (never overlaps board)
      const ctkBoard = document.querySelector('.ctk-board');
      const solverBar = document.getElementById('solverBar');
      if (ctkBoard && solverBar) {
        let guide = document.getElementById('nexus-solver-guide');
        if (!guide) {
          guide = document.createElement('div');
          guide.id = 'nexus-solver-guide';
          guide.className = 'nexus-solver-guide';
          guide.innerHTML = `
            <div class="nexus-solver-guide-title">HIZLI GİRİŞ (ÇÖZÜCÜ)</div>
            <div class="nexus-guide-row"><span>Temiz kare aç</span><kbd>1–5 / K</kbd></div>
            <div class="nexus-guide-row"><span>Tuzaklı kare aç</span><kbd>Shift + 1–5</kbd></div>
            <div class="nexus-guide-row"><span>Geri al</span><kbd>Z / ⌫</kbd></div>
          `;
          document.body.appendChild(guide);
        }
        guide.classList.toggle('visible', solverBar.classList.contains('show'));
      }

      // Clean technical labels
      document.querySelectorAll('.section-lbl span, .board-head span, .toggle-row span, .toggle-row label').forEach((el) => {
        if (el.childNodes.length === 1 && el.childNodes[0].nodeType === 3) {
          let txt = el.textContent;
          if (txt.includes('5×5 ')) txt = txt.replace('5×5 ', '');
          if (txt.includes('(M=64 CRN)')) txt = txt.replace(' (M=64 CRN)', '');
          if (txt.includes('→ 2×2 →')) txt = '';
          if (txt.includes('(+0p)') || txt.includes('(+0P)')) txt = txt.replace(/\s*\(\+?\d+[pP]\)/, '');
          if (txt !== el.textContent) el.textContent = txt;
        }
      });
    } finally {
      polishing = false;
    }
  }

  // Custom Frosted-Glass Select Dropdowns
  function enhanceSelects() {
    document.querySelectorAll('select:not(.nexus-select-native)').forEach((sel) => {
      if (sel.closest('.nexus-select-wrap')) return;
      const wrap = document.createElement('div');
      wrap.className = 'nexus-select-wrap';
      sel.parentNode.insertBefore(wrap, sel);
      sel.classList.add('nexus-select-native');
      wrap.appendChild(sel);

      const trigger = document.createElement('button');
      trigger.type = 'button';
      trigger.className = 'nexus-select-trigger';
      const labelSpan = document.createElement('span');
      const chevron = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      chevron.setAttribute('viewBox', '0 0 24 24');
      chevron.setAttribute('fill', 'none');
      chevron.setAttribute('stroke', 'currentColor');
      chevron.setAttribute('stroke-width', '2.5');
      chevron.setAttribute('class', 'nexus-select-chevron');
      chevron.innerHTML = '<polyline points="6 9 12 15 18 9"/>';
      trigger.append(labelSpan, chevron);

      const menu = document.createElement('div');
      menu.className = 'nexus-select-menu';

      const syncOpts = () => {
        const currentOpt = sel.options[sel.selectedIndex];
        labelSpan.textContent = currentOpt ? currentOpt.textContent : '';
        menu.innerHTML = '';
        Array.from(sel.options).forEach((opt) => {
          const item = document.createElement('button');
          item.type = 'button';
          item.className = `nexus-select-opt${opt.value === sel.value ? ' active' : ''}`;
          item.textContent = opt.textContent;
          item.addEventListener('click', (ev) => {
            ev.stopPropagation();
            sel.value = opt.value;
            sel.dispatchEvent(new Event('change', { bubbles: true }));
            wrap.classList.remove('open');
            syncOpts();
            sfxTick();
          });
          menu.appendChild(item);
        });
      };
      syncOpts();

      trigger.addEventListener('click', (ev) => {
        ev.stopPropagation();
        document.querySelectorAll('.nexus-select-wrap.open').forEach((w) => {
          if (w !== wrap) w.classList.remove('open');
        });
        wrap.classList.toggle('open');
        sfxTick();
      });

      sel.addEventListener('change', syncOpts);
      wrap.append(trigger, menu);
    });
  }

  document.addEventListener('click', () => {
    document.querySelectorAll('.nexus-select-wrap.open').forEach((w) => w.classList.remove('open'));
  });

  // Gamification SFX for solvers without native audio engine (capture phase + right-click discard support)
  if (!hasNativeVol) {
    document.addEventListener('click', (e) => {
      if (e.target.closest('.btn-apply, .btn-amber')) sfxApply();
      else if (e.target.closest('.ctk-board .cell, .tile, .d-cell, .pick-btn')) sfxFlip();
      else if (e.target.closest('.tab, .btn:not(.btn-amber):not(.btn-apply)')) sfxTick();
    }, true);

    // Okey right-click tile discard SFX
    document.addEventListener('contextmenu', (e) => {
      if (e.target.closest('.hand-row .tile')) {
        sfxTick();
      }
    }, true);
  }

  enhanceSelects();
  polishUI();
  let polishScheduled = false;
  function schedulePolishUI() {
    if (polishScheduled) return;
    polishScheduled = true;
    requestAnimationFrame(() => {
      polishScheduled = false;
      polishUI();
    });
  }
  const appEl = document.querySelector('.app');
  if (appEl && 'MutationObserver' in window) {
    const mo = new MutationObserver(schedulePolishUI);
    mo.observe(appEl, { childList: true, subtree: true, characterData: true });
    const solverBarEl = document.getElementById('solverBar');
    if (solverBarEl) {
      mo.observe(solverBarEl, { attributes: true, attributeFilter: ['class'] });
    }
    const doneBannerEl = document.getElementById('doneBanner');
    if (doneBannerEl) {
      mo.observe(doneBannerEl, { attributes: true, attributeFilter: ['class'] });
    }
  }

  // Epic Sparkling Win Celebration for Balık (#winModal)
  function spawnWinSparkles() {
    const p = getProfile();
    const cx = window.innerWidth / 2;
    const cy = window.innerHeight / 2;
    const colors = [p.color, '#f5c451', '#ffffff'];
    for (let i = 0; i < 34; i++) {
      const sp = document.createElement('div');
      sp.className = 'nexus-sparkle-particle';
      const angle = (Math.PI * 2 * i) / 34 + (Math.random() - 0.5) * 0.3;
      const dist = 90 + Math.random() * 230;
      sp.style.left = `${cx}px`;
      sp.style.top = `${cy}px`;
      sp.style.background = colors[i % colors.length];
      sp.style.boxShadow = `0 0 10px ${colors[i % colors.length]}`;
      sp.style.setProperty('--dx', `${Math.cos(angle) * dist}px`);
      sp.style.setProperty('--dy', `${Math.sin(angle) * dist}px`);
      document.body.appendChild(sp);
      setTimeout(() => sp.remove(), 1200);
    }
  }

  const winModal = document.getElementById('winModal');
  if (winModal && 'MutationObserver' in window) {
    let wasShown = false;
    const winObs = new MutationObserver(() => {
      const isShown = winModal.classList.contains('show');
      if (isShown && !wasShown) {
        wasShown = true;
        const iconEl = winModal.querySelector('.modal-icon');
        if (iconEl && !iconEl.querySelector('img')) {
          iconEl.innerHTML = `<img class="nexus-win-chest" src="${sharedBase}assets/wiki/chest-fish-gold.png" alt="Sandık" />`;
        }
        spawnWinSparkles();
        setTimeout(spawnWinSparkles, 280);
      } else if (!isShown) {
        wasShown = false;
      }
    });
    winObs.observe(winModal, { attributes: true, attributeFilter: ['class'] });
  }

  // Unified Theme-Reactive Grid, Radial Glow & Particle Canvas across all solvers
  const AMBIENT_PALETTES = {
    yakut:   { p: '255, 68, 92',   s: '245, 196, 81' },
    grena:   { p: '251, 146, 60',  s: '245, 158, 11' },
    yesim:   { p: '46, 229, 157',  s: '56, 189, 248' },
    safir:   { p: '59, 130, 246',  s: '103, 232, 249' },
    ametist: { p: '192, 132, 252', s: '244, 114, 182' },
    elmas:   { p: '226, 232, 240', s: '125, 211, 252' },
    oniks:   { p: '245, 196, 81',  s: '156, 163, 175' },
  };

  (function initUnifiedAmbientCanvas() {
    const canvas = document.getElementById('ambientCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let w = 0, h = 0;
    let rafId = null;
    const mouse = { x: -9999, y: -9999, active: false };
    function resize() {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);
    window.addEventListener('pointermove', (e) => {
      mouse.x = e.clientX;
      mouse.y = e.clientY;
      mouse.active = true;
    }, { passive: true });
    window.addEventListener('pointerleave', () => { mouse.active = false; });

    const spriteField = typeof window.createNexusSpriteField === 'function'
      ? window.createNexusSpriteField({
          sharedBase,
          count: 20,
          getPalette: () => {
            const tid = document.documentElement.getAttribute('data-theme') || 'yakut';
            return AMBIENT_PALETTES[tid] || AMBIENT_PALETTES.yakut;
          },
          onCollectSound: sfxCollect,
        })
      : null;

    if (spriteField) {
      window.addEventListener('pointerdown', (e) => {
        spriteField.handlePointerDown(e);
      });
    }

    function draw(t) {
      if (document.hidden) {
        rafId = null;
        return;
      }
      const themeId = document.documentElement.getAttribute('data-theme') || 'yakut';
      const pal = AMBIENT_PALETTES[themeId] || AMBIENT_PALETTES.yakut;

      ctx.clearRect(0, 0, w, h);

      // Interactive cursor aura
      if (mouse.active) {
        const mg = ctx.createRadialGradient(mouse.x, mouse.y, 4, mouse.x, mouse.y, 170);
        mg.addColorStop(0, `rgba(${pal.p}, 0.09)`);
        mg.addColorStop(1, 'rgba(5, 5, 8, 0)');
        ctx.fillStyle = mg;
        ctx.fillRect(mouse.x - 170, mouse.y - 170, 340, 340);
      }

      if (spriteField) {
        spriteField.updateAndDraw(ctx, w, h, t, mouse);
      }

      rafId = requestAnimationFrame(draw);
    }

    document.addEventListener('visibilitychange', () => {
      if (document.hidden && rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && !rafId) {
        rafId = requestAnimationFrame(draw);
      }
    });

    if (!document.hidden) {
      rafId = requestAnimationFrame(draw);
    }
  })();

  // Clean Public Extension API for Current & Future Events
  function setGuide(title, rows) {
    let guide = document.getElementById('nexus-solver-guide');
    if (!title || !Array.isArray(rows) || !rows.length) {
      if (guide) guide.classList.remove('visible');
      return;
    }
    if (!guide) {
      guide = document.createElement('div');
      guide.id = 'nexus-solver-guide';
      guide.className = 'nexus-solver-guide';
      document.body.appendChild(guide);
    }
    guide.innerHTML = '';
    const titleEl = document.createElement('div');
    titleEl.className = 'nexus-solver-guide-title';
    titleEl.textContent = title;
    guide.appendChild(titleEl);
    rows.forEach((row) => {
      const label = Array.isArray(row) ? row[0] : row.label;
      const keys = Array.isArray(row) ? row[1] : row.keys;
      const rowEl = document.createElement('div');
      rowEl.className = 'nexus-guide-row';
      const span = document.createElement('span');
      span.textContent = label || '';
      const kbd = document.createElement('kbd');
      kbd.textContent = keys || '';
      rowEl.append(span, kbd);
      guide.appendChild(rowEl);
    });
    guide.classList.add('visible');
  }

  window.NexusTheme = {
    getEvent: () => activeEvent,
    sharedBase,
    siteRoot,
    sfx: (name) => {
      if (name === 'click' || name === 'flip') sfxFlip();
      else if (name === 'apply') sfxApply();
      else if (name === 'tick') sfxTick();
      else if (name === 'celebrate') sfxCelebration();
    },
    shootBeam: (containerEl, color) => shootBeam(containerEl, color),
    celebrate: (containerEl) => {
      shootBeam(containerEl || document.querySelector('.card'), null);
      spawnWinSparkles();
      setTimeout(spawnWinSparkles, 260);
      sfxCelebration();
    },
    setGuide,
  };

  // Global Keyboard Shortcuts (T = Cycle Simya Theme, M = Toggle Sound)
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
    const key = e.key.toLowerCase();
    if (key === 't') {
      const cur = document.documentElement.getAttribute('data-theme') || 'yakut';
      const idx = STONES.findIndex((s) => s.id === cur);
      const next = STONES[(idx + 1) % STONES.length];
      applyTheme(next.id, true);
    } else if (key === 'm') {
      const muteBtn = document.getElementById('btnMute') || document.querySelector('.nexus-vol-btn');
      if (muteBtn) muteBtn.click();
    }
  });
})();
