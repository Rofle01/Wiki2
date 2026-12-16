/* ==========================================================================
   YABBY // 倚天2 — Single Source of Truth Event Registry
   ========================================================================== */
(() => {
  'use strict';

  window.NEXUS_EVENTS = [
    {
      slug: 'balik',
      path: 'events/balik/',
      modelTag: 'YABBY',
      name: 'Balık Yapbozu',
      shortLabel: 'Balık',
      pillLabel: 'BALIK',
      relicSub: 'Her parça bir hamle, her hamle altın kader.',
      cardDesc: 'Yabby, gelen her yapboz parçasını en az hamleyle yerleştirir, Altın Balık Sandığı rotasını anında çizer.',
      icon: 'assets/wiki/yabbie.png',
      iconAlt: 'Yabbie Yengeci',
      cardImg: 'assets/wiki/chest-fish-gold.png',
      engineType: 'onnx',
      modelFile: 'yabby.onnx',
      featured: true
    },
    {
      slug: 'okey',
      path: 'events/okey/',
      modelTag: 'YANCI',
      name: 'İmparatorluk Okeyi',
      shortLabel: 'Okey',
      pillLabel: 'OKEY',
      relicSub: 'Gizli desteyi okuyan zekâ, masayı önceden görür.',
      cardDesc: 'Yancı, elindeki taşları ve kalan desteyi analiz ederek en yüksek puanı getirecek atışı saniyeler içinde seçer.',
      icon: 'assets/wiki/okey-icon.png',
      iconAlt: 'Okey Kart Oyunu',
      cardImg: 'assets/wiki/chest-gold.png',
      engineType: 'onnx',
      modelFile: 'yabby_okey.onnx',
      featured: false
    },
    {
      slug: 'krali-yakala',
      path: 'events/krali-yakala/',
      modelTag: 'YARGI',
      name: 'Kralı Yakala',
      shortLabel: 'Kralı Yakala',
      pillLabel: 'KRAL',
      relicSub: 'Tuzaklar gölgede saklanır; doğru hamle Kral’ı açığa çıkarır.',
      cardDesc: 'Yargı, kapalı kartların ardındaki tuzakları sezer, en güvenli hamleyle Kral’ı avlamana rehberlik eder.',
      icon: 'assets/wiki/king-deck.png',
      iconAlt: 'Kral Destesi',
      cardImg: 'assets/wiki/king-card-k.png',
      engineType: 'js-inline',
      modelFile: null,
      featured: false
    },
    {
      slug: 'kahin',
      path: 'events/kahin/',
      modelTag: 'KÂHİN',
      name: 'Kâhin Yarışması',
      shortLabel: 'Kâhin',
      pillLabel: 'KÂHİN',
      relicSub: 'Gizli kartın rengi ipucu fısıldar; doğru hamle zaferi getirir.',
      cardDesc: 'Kâhin, rakibin elindeki siyah ve beyaz kartları takip eder, her tur en yüksek jetonu getirecek kartı seçer.',
      icon: 'assets/wiki/kahin-tarot-set.png',
      iconAlt: 'Tarot Seti',
      cardImg: 'assets/wiki/chest-kahin-gold.png',
      engineType: 'js-inline',
      modelFile: null,
      featured: false
    },
    {
      slug: 'yutnori',
      path: 'events/yutnori/',
      modelTag: 'YAZGI',
      name: 'Yutnori',
      shortLabel: 'Yutnori',
      pillLabel: 'YUTNORİ',
      relicSub: 'Çubuklar havada döner; doğru taş hamlesi Altın Kupa’ya koşar.',
      cardDesc: 'Yazgı, her turda hangi atışı seçeceğini ve taşını nereye süreceğini hesaplayıp seni Altın Kupa’ya taşır.',
      icon: 'assets/wiki/yutnori-board.png',
      iconAlt: 'Yutnori Oyun Tahtası',
      cardImg: 'assets/wiki/yutnori-cup-gold.png',
      engineType: 'onnx',
      modelFile: 'yabby_yutnori.onnx',
      featured: false
    },
    {
      slug: 'canavar-uclusu',
      path: 'events/canavar-uclusu/',
      modelTag: 'YANKI',
      name: 'Canavar Üçlüsü',
      shortLabel: 'Canavar Üçlüsü',
      pillLabel: 'CANAVAR',
      relicSub: 'Kapalı kartlar sırrını saklar; keskin hafıza her üçlüyü yakalar.',
      cardDesc: 'Yankı, açılan her kartı aklında tutar, en az hamlede üçlüleri eşleştirip Altın Sandığa ulaşmanı sağlar.',
      icon: 'assets/wiki/canavar-card-box.png',
      iconAlt: 'Altın Canavar Kartı Kutusu',
      cardImg: 'assets/wiki/chest-canavar-gold.png',
      engineType: 'js-inline',
      modelFile: null,
      featured: false
    }
  ];

  window.NEXUS_ROADMAP = [];

  window.getNexusEvent = function getNexusEvent(slug) {
    if (!slug || !Array.isArray(window.NEXUS_EVENTS)) return null;
    return window.NEXUS_EVENTS.find((ev) => ev.slug === slug) || null;
  };

  // Shared interactive floating Metin2 event-item sprite field for background canvases
  const EVENT_SPRITE_FILES = [
    'yabbie.png',
    'chest-fish-gold.png',
    'chest-fish-puzzle.png',
    'okey-icon.png',
    'chest-gold.png',
    'chest-silver.png',
    'chest-bronze.png',
    'king-deck.png',
    'king-card-k.png',
    'king-card-5.png',
    'king-card-4.png',
    'king-card-3.png',
    'king-card-2.png',
    'king-card-1.png',
    'kahin-tarot-set.png',
    'chest-kahin-gold.png',
    'yutnori-board.png',
    'yutnori-cup-gold.png',
    'canavar-card-box.png',
    'chest-canavar-gold.png',
    'dragon-crest.png',
    'metin-stone.png',
    'simya-yakut.png',
    'simya-grena.png',
    'simya-yesim.png',
    'simya-safir.png',
    'simya-ametist.png',
    'simya-elmas.png',
    'simya-oniks.png',
  ];

  const DEFAULT_BLOCKED_SELECTOR = [
    'button', 'a', 'input', 'select', 'textarea', 'label',
    '.card', '.cell', '.tile', '.h-card', '.deck-tile',
    '.navbar', '.topbar', '.hub-switch', '.tabs', '.vol-pill',
    '.nexus-theme-pills', '.nexus-solver-guide', '.nexus-select-wrap',
    '.relic-card', '.model-card', '.next-solver-stage', '.metin-widget', '.quick-dock', '.modal'
  ].join(', ');

  window.createNexusSpriteField = function createNexusSpriteField(opts = {}) {
    const sharedBase = opts.sharedBase || 'shared/';
    const getPalette = opts.getPalette || (() => ({ p: '255, 68, 92', s: '245, 196, 81' }));
    const onCollectSound = typeof opts.onCollectSound === 'function' ? opts.onCollectSound : () => {};
    const blockedSelector = opts.blockedSelector || DEFAULT_BLOCKED_SELECTOR;
    const count = opts.count || 20;

    const images = EVENT_SPRITE_FILES.map(() => new Image());
    const loadSprites = () => {
      EVENT_SPRITE_FILES.forEach((file, idx) => {
        images[idx].decoding = 'async';
        images[idx].src = `${sharedBase}assets/wiki/${file}`;
      });
    };
    if (typeof window.requestIdleCallback === 'function') {
      window.requestIdleCallback(loadSprites, { timeout: 600 });
    } else {
      setTimeout(loadSprites, 120);
    }

    const items = [];
    const rings = [];
    const sparks = [];

    function spawnItem(w, h, fadeIn = false) {
      const ww = Math.max(320, w || window.innerWidth);
      const hh = Math.max(240, h || window.innerHeight);
      const speed = 0.22 + Math.random() * 0.34;
      const angle = Math.random() * Math.PI * 2;
      return {
        imgIdx: Math.floor(Math.random() * images.length),
        x: Math.random() * ww,
        y: Math.random() * hh,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        size: 18 + Math.random() * 9,
        rot: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 0.012,
        baseAlpha: 0.42 + Math.random() * 0.24,
        fade: fadeIn ? 0.01 : 1,
        phase: Math.random() * Math.PI * 2,
        popping: false,
        life: 1,
      };
    }

    for (let i = 0; i < count; i++) {
      items.push(spawnItem(window.innerWidth, window.innerHeight, false));
    }

    function handlePointerDown(e) {
      if (e.button !== 0 && e.button !== undefined) return false;
      const target = e.target;
      if (target && typeof target.closest === 'function' && target.closest(blockedSelector)) {
        return false;
      }
      const cx = e.clientX;
      const cy = e.clientY;
      let hit = null;
      let bestDist = Infinity;
      for (const it of items) {
        if (it.popping || it.fade < 0.25) continue;
        const dx = it.x - cx;
        const dy = it.y - cy;
        const dist = Math.hypot(dx, dy);
        if (dist <= it.size * 1.25 && dist < bestDist) {
          bestDist = dist;
          hit = it;
        }
      }
      if (!hit) return false;

      hit.popping = true;
      hit.life = 1;
      hit.vy = -4.2 - Math.random() * 1.4;
      hit.vx = (Math.random() - 0.5) * 2.4;
      hit.vRot = (hit.vRot >= 0 ? 1 : -1) * (0.14 + Math.random() * 0.08);

      rings.push({ x: hit.x, y: hit.y, r: hit.size * 0.4, maxR: hit.size * 2.4, life: 1 });
      for (let i = 0; i < 14; i++) {
        const a = (Math.PI * 2 * i) / 14 + (Math.random() - 0.5) * 0.35;
        const sp = 1.4 + Math.random() * 3.0;
        sparks.push({
          x: hit.x,
          y: hit.y,
          vx: Math.cos(a) * sp,
          vy: Math.sin(a) * sp - 0.8,
          r: 1.4 + Math.random() * 1.8,
          life: 1,
          decay: 0.022 + Math.random() * 0.016,
          secondary: i % 2 === 1,
        });
      }

      onCollectSound(hit);
      return true;
    }

    function updateAndDraw(ctx, w, h, t, mouse) {
      const pal = getPalette();

      // Update & draw floating event sprites
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (it.popping) {
          it.x += it.vx;
          it.y += it.vy;
          it.vy += 0.16; // bounce gravity
          it.rot += it.vRot;
          it.life -= 0.022;
          if (it.life <= 0) {
            items[i] = spawnItem(w, h, true);
            continue;
          }
        } else {
          if (it.fade < 1) it.fade = Math.min(1, it.fade + 0.02);
          it.x += it.vx;
          it.y += it.vy + Math.sin(t * 0.0014 + it.phase) * 0.12;
          it.rot += it.vRot;
          const pad = it.size * 1.5;
          if (it.x < -pad) it.x = w + pad;
          if (it.x > w + pad) it.x = -pad;
          if (it.y < -pad) it.y = h + pad;
          if (it.y > h + pad) it.y = -pad;
        }

        const img = images[it.imgIdx];
        if (!img || !img.complete || img.naturalWidth === 0) continue;

        let hoverScale = 1;
        let hoverGlow = 0;
        if (!it.popping && mouse && mouse.active) {
          const d = Math.hypot(it.x - mouse.x, it.y - mouse.y);
          if (d < 72) {
            const k = 1 - d / 72;
            hoverScale = 1 + k * 0.24;
            hoverGlow = k;
          }
        }

        const popScale = it.popping
          ? (it.life > 0.72 ? 1 + (1 - it.life) * 1.5 : Math.max(0.15, it.life * 1.45))
          : 1;
        const drawSize = it.size * hoverScale * popScale;
        const alpha = it.popping
          ? Math.max(0, it.life)
          : it.baseAlpha * it.fade + hoverGlow * 0.3;

        ctx.save();
        ctx.translate(it.x, it.y);
        ctx.rotate(it.rot);

        if (it.popping || hoverGlow > 0.08) {
          const glowAlpha = it.popping ? it.life * 0.45 : hoverGlow * 0.28;
          const rg = ctx.createRadialGradient(0, 0, 2, 0, 0, drawSize * 0.95);
          rg.addColorStop(0, `rgba(${pal.s}, ${glowAlpha.toFixed(3)})`);
          rg.addColorStop(1, 'rgba(5, 5, 8, 0)');
          ctx.fillStyle = rg;
          ctx.beginPath();
          ctx.arc(0, 0, drawSize * 0.95, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.globalAlpha = Math.min(1, Math.max(0, alpha));
        ctx.drawImage(img, -drawSize / 2, -drawSize / 2, drawSize, drawSize);
        ctx.restore();
      }

      // Expanding click glow rings
      for (let i = rings.length - 1; i >= 0; i--) {
        const rg = rings[i];
        rg.r += (rg.maxR - rg.r) * 0.14;
        rg.life -= 0.032;
        if (rg.life <= 0) {
          rings.splice(i, 1);
          continue;
        }
        ctx.save();
        ctx.beginPath();
        ctx.arc(rg.x, rg.y, rg.r, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(${pal.s}, ${(rg.life * 0.72).toFixed(3)})`;
        ctx.lineWidth = 2 * rg.life;
        ctx.stroke();
        ctx.restore();
      }

      // Pop sparkle particles
      for (let i = sparks.length - 1; i >= 0; i--) {
        const sp = sparks[i];
        sp.x += sp.vx;
        sp.y += sp.vy;
        sp.vy += 0.05;
        sp.vx *= 0.96;
        sp.life -= sp.decay;
        if (sp.life <= 0) {
          sparks.splice(i, 1);
          continue;
        }
        const rgb = sp.secondary ? pal.s : pal.p;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, sp.r * sp.life, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${rgb}, ${(sp.life * 0.9).toFixed(3)})`;
        ctx.fill();
      }
    }

    return { updateAndDraw, handlePointerDown };
  };
})();
