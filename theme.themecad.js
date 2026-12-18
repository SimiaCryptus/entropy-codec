export default {
  project: 'Entropy Codec Studio',

  output: {
    css: 'web/themes.css',
    manifest: 'web/theme-manifest.js',
    prefix: 'color-',
    format: 'oklch',
    scope: ':root',
    switchMode: ['media', 'attribute'],
    defaultTheme: 'dark',
    fallback: false,
  },

  pcad: `# Cognotik Tools — one OKLab colour model, 13 standardized themes (aligned with GitScope)
space oklab
units none deg
gamut srgb

# ---- variables (locked design parameters overridden per theme) ----------
var stepL       =  0.044  locked      # surface lightness step (+ in dark, - in light)
var surfaceDC   =  0.008  locked      # subtle chroma lift on elevated surfaces
var hoverStep   =  0.055  locked      # brand hover lightness delta
var a2HoverStep = -0.026  locked      # accent2 hover lightness delta
var a2HoverDH   = -12     locked      # accent2 hover hue shift
var textC       =  7.0    locked      # AAA body text contrast floor
var mutedC      =  4.5    locked      # AA secondary text contrast floor
var borderC     =  3.0    locked      # WCAG UI component border contrast floor
var accent2C    =  0.140  locked      # complementary accent chroma
var accent2DH   =  52     locked      # brand-to-accent2 hue offset in degrees
var statusC     =  0.130  locked      # semantic badge chroma
var successH    =  148    locked      # semantic success hue
var warningH    =  60     locked      # semantic warning hue

# ---- inputs -------------------------------------------------------------
point canvas      at #0a0d14                 anchor       label "canvas"
point brand       at #58a6ff                 anchor       label "brand"
point warmth      at oklch(24% 0.020 266)    orientation  label "warmth"
point readingGray at oklch(66% 0.018 255)    orientation  label "reading-gray"

# ---- outputs (seeds = observed Cognotik Tools dark values) --------------
point surface1     at oklch(20.0% 0.020 266)  derived label "surface-1"
point surface2     at oklch(24.4% 0.022 266)  derived label "surface-2"
point border       at oklch(54.0% 0.018 255)  derived label "border"
point text         at oklch(93.6% 0.018 255)  derived label "text"
point textMuted    at oklch(68.0% 0.018 255)  derived label "text-muted"
point link         at #58a6ff                 derived label "link"
point brandHover   at oklch(77.0% 0.120 253)  derived label "brand-hover"
point accent2      at oklch(74.0% 0.140 305)  derived label "accent-2"
point accent2Hover at oklch(71.4% 0.140 293)  derived label "accent-2-hover"
point success      at oklch(80.0% 0.130 148)  derived label "success"
point warning      at oklch(81.0% 0.130 60)   derived label "warning"
point highlight    at oklch(90.0% 0.090 84)   derived label "highlight"
point onAccent     at oklch(16.0% 0.020 253)  derived label "on-accent"

# ---- surface ramp -------------------------------------------------------
dL canvas surface1 = stepL
dL surface1 surface2 = stepL
lock H warmth surface1 surface2 weight 0.3
lock C surface1 surface2
dC canvas surface2 = surfaceDC

# ---- reading & border family --------------------------------------------
lock H readingGray text textMuted border
lock C readingGray text textMuted border
contrast text canvas        >= textC         note "AAA body text on canvas"
contrast text surface2      >= textC         note "AAA body text on cards"
contrast textMuted canvas   >= mutedC        note "AA secondary text on canvas"
contrast textMuted surface2 >= mutedC        note "AA secondary text on cards"
contrast border canvas      = borderC        note "WCAG UI border floor"

# ---- links & brand hover ------------------------------------------------
lock H brand link brandHover
lock C brand link
contrast link canvas   >= 4.5                note "AA link legibility on canvas"
contrast link surface2 >= 4.5                note "AA link legibility on cards"
distance link brand -> min weight 0.2
dL brand brandHover = hoverStep
C brandHover <= 0.22
contrast brandHover canvas >= 4.5

# ---- second accent (tag chips & active chrome) --------------------------
dH brand accent2 = accent2DH
C accent2 = accent2C
contrast accent2 canvas   >= 4.5
contrast accent2 surface2 >= 4.5
lock C accent2 accent2Hover
dL accent2 accent2Hover = a2HoverStep
dH accent2 accent2Hover = a2HoverDH
contrast accent2Hover canvas >= 4.5

# ---- semantic status & highlight ----------------------------------------
H success = successH
C success = statusC
contrast success canvas   >= 4.5
contrast success surface2 >= 4.5

H warning = warningH
C warning = statusC
contrast warning canvas   >= 4.5
contrast warning surface2 >= 4.5

dH warning highlight = 24
C highlight <= 0.11
contrast highlight canvas   >= 7.0
contrast highlight surface2 >= 4.5

# ---- foreground on filled controls --------------------------------------
lock H brand onAccent
C onAccent = 0.020
contrast onAccent brand        >= 4.5
contrast onAccent brandHover   >= 4.5
contrast onAccent accent2      >= 4.5
contrast onAccent accent2Hover >= 4.5
contrast onAccent success      >= 4.5
contrast onAccent warning      >= 4.5

# ---- themes (13 standardized palettes aligned with GitScope) ------------
theme dark {
  # Observed Cognotik Tools default dark theme (Midnight)
  canvas      at #0a0d14
  brand       at #58a6ff
  warmth      at oklch(24% 0.020 266)
  readingGray at oklch(66% 0.018 255)
}

theme synthwave {
  # Royal ultraviolet-plum canvas with neon magenta & electric cyan
  canvas      at oklch(26.5% 0.115 292)
  brand       at oklch(74.0% 0.230 348)
  warmth      at oklch(34% 0.125 288)
  readingGray at oklch(80% 0.035 295)
  var stepL       =  0.046
  var surfaceDC   =  0.012
  var hoverStep   =  0.045
  var accent2C    =  0.115
  var accent2DH   =  168
  var statusC     =  0.125
  surface1     at oklch(31.1% 0.127 288)
  surface2     at oklch(35.7% 0.127 288)
  border       at oklch(58.0% 0.035 295)
  text         at oklch(95.0% 0.035 295)
  textMuted    at oklch(77.0% 0.035 295)
  link         at oklch(77.0% 0.210 348)
  brandHover   at oklch(78.5% 0.200 348)
  accent2      at oklch(84.0% 0.115 156)
  accent2Hover at oklch(81.4% 0.115 144)
  success      at oklch(84.0% 0.125 148)
  warning      at oklch(86.0% 0.125 60)
  highlight    at oklch(94.0% 0.090 84)
  onAccent     at oklch(16.0% 0.020 348)
}

theme cyberAmber {
  # Roasted umber-bronze canvas with molten amber gold & cobalt
  canvas      at oklch(27.5% 0.072 48)
  brand       at oklch(82.5% 0.175 84)
  warmth      at oklch(35% 0.082 54)
  readingGray at oklch(80% 0.032 68)
  var stepL       =  0.046
  var surfaceDC   =  0.010
  var hoverStep   =  0.038
  var accent2C    =  0.120
  var accent2DH   =  160
  var statusC     =  0.125
  surface1     at oklch(32.1% 0.082 54)
  surface2     at oklch(36.7% 0.082 54)
  border       at oklch(57.0% 0.032 68)
  text         at oklch(95.0% 0.032 68)
  textMuted    at oklch(78.0% 0.032 68)
  link         at oklch(82.5% 0.175 84)
  brandHover   at oklch(86.3% 0.155 84)
  accent2      at oklch(80.0% 0.120 244)
  accent2Hover at oklch(77.4% 0.120 232)
  success      at oklch(84.0% 0.125 148)
  warning      at oklch(86.0% 0.125 60)
  highlight    at oklch(94.0% 0.090 84)
  onAccent     at oklch(16.0% 0.020 84)
}

theme nordic {
  # Deep twilight fjord blue canvas with glacial cyan & aurora coral
  canvas      at oklch(30.5% 0.082 244)
  brand       at oklch(84.0% 0.135 198)
  warmth      at oklch(38% 0.088 238)
  readingGray at oklch(82% 0.028 232)
  var stepL       =  0.044
  var surfaceDC   =  0.010
  var hoverStep   =  0.038
  var accent2C    =  0.120
  var accent2DH   =  178
  var statusC     =  0.125
  surface1     at oklch(34.9% 0.092 238)
  surface2     at oklch(39.3% 0.092 238)
  border       at oklch(62.0% 0.028 232)
  text         at oklch(96.0% 0.028 232)
  textMuted    at oklch(80.0% 0.028 232)
  link         at oklch(84.0% 0.135 198)
  brandHover   at oklch(87.8% 0.118 198)
  accent2      at oklch(82.0% 0.120 16)
  accent2Hover at oklch(79.4% 0.120 4)
  success      at oklch(85.0% 0.125 148)
  warning      at oklch(87.0% 0.125 60)
  highlight    at oklch(95.0% 0.085 84)
  onAccent     at oklch(16.0% 0.020 198)
}

theme emerald {
  # Lush botanical pine-malachite canvas with sunlit jade & wild orchid
  canvas      at oklch(28.0% 0.076 164)
  brand       at oklch(84.0% 0.165 142)
  warmth      at oklch(36% 0.084 160)
  readingGray at oklch(80% 0.028 158)
  var stepL       =  0.044
  var surfaceDC   =  0.010
  var hoverStep   =  0.036
  var accent2C    =  0.120
  var accent2DH   =  175
  var statusC     =  0.125
  var successH    =  175
  surface1     at oklch(32.4% 0.086 160)
  surface2     at oklch(36.8% 0.086 160)
  border       at oklch(59.0% 0.028 158)
  text         at oklch(95.0% 0.028 158)
  textMuted    at oklch(78.0% 0.028 158)
  link         at oklch(84.0% 0.165 142)
  brandHover   at oklch(87.6% 0.145 142)
  accent2      at oklch(81.0% 0.120 317)
  accent2Hover at oklch(78.4% 0.120 305)
  success      at oklch(84.0% 0.125 175)
  warning      at oklch(86.0% 0.125 60)
  highlight    at oklch(94.0% 0.085 84)
  onAccent     at oklch(16.0% 0.020 142)
}

theme crimson {
  # Deep burgundy-garnet velvet canvas with molten tangerine & electric aqua
  canvas      at oklch(26.5% 0.095 16)
  brand       at oklch(78.0% 0.185 42)
  warmth      at oklch(34% 0.102 20)
  readingGray at oklch(80% 0.028 24)
  var stepL       =  0.046
  var surfaceDC   =  0.010
  var hoverStep   =  0.042
  var accent2C    =  0.115
  var accent2DH   =  158
  var statusC     =  0.125
  surface1     at oklch(31.1% 0.105 20)
  surface2     at oklch(35.7% 0.105 20)
  border       at oklch(58.0% 0.028 24)
  text         at oklch(95.0% 0.028 24)
  textMuted    at oklch(77.0% 0.028 24)
  link         at oklch(78.0% 0.185 42)
  brandHover   at oklch(82.2% 0.165 42)
  accent2      at oklch(84.0% 0.115 200)
  accent2Hover at oklch(81.4% 0.115 188)
  success      at oklch(84.0% 0.125 148)
  warning      at oklch(86.0% 0.125 60)
  highlight    at oklch(94.0% 0.090 84)
  onAccent     at oklch(16.0% 0.020 42)
}

theme highContrast {
  # High-contrast obsidian dark theme (WCAG AAA+ text & AA+ borders)
  canvas      at oklch(11.0% 0.005 261)
  brand       at oklch(90.0% 0.175 95)
  warmth      at oklch(20% 0.010 261)
  readingGray at oklch(85% 0.006 258)
  var stepL       =  0.050
  var surfaceDC   =  0.005
  var hoverStep   =  0.035
  var textC       = 12.0
  var mutedC      =  7.0
  var borderC     =  4.5
  var accent2C    =  0.110
  var accent2DH   = -175
  var statusC     =  0.140
  surface1     at oklch(16.0% 0.010 261)
  surface2     at oklch(21.0% 0.010 261)
  border       at oklch(60.0% 0.006 258)
  text         at oklch(98.0% 0.006 258)
  textMuted    at oklch(79.0% 0.006 258)
  link         at oklch(90.0% 0.175 95)
  brandHover   at oklch(93.5% 0.125 95)
  accent2      at oklch(80.0% 0.110 280)
  accent2Hover at oklch(77.4% 0.110 268)
  success      at oklch(84.0% 0.140 148)
  warning      at oklch(86.0% 0.140 60)
  highlight    at oklch(94.0% 0.090 84)
  onAccent     at oklch(14.0% 0.020 95)
}

theme light {
  # Crisp cool daylight slate theme for prefers-color-scheme: light
  canvas      at oklch(95.8% 0.012 248)
  brand       at oklch(48.0% 0.165 252)
  warmth      at oklch(89% 0.018 248)
  readingGray at oklch(42% 0.022 252)
  var stepL       = -0.034
  var surfaceDC   =  0.006
  var hoverStep   = -0.048
  var a2HoverStep = -0.040
  var accent2C    =  0.135
  var accent2DH   =  52
  var statusC     =  0.120
  surface1     at oklch(92.4% 0.018 248)
  surface2     at oklch(89.0% 0.018 248)
  border       at oklch(59.0% 0.022 252)
  text         at oklch(22.0% 0.022 252)
  textMuted    at oklch(44.0% 0.022 252)
  link         at oklch(48.0% 0.165 252)
  brandHover   at oklch(43.2% 0.155 252)
  accent2      at oklch(47.0% 0.135 304)
  accent2Hover at oklch(43.0% 0.135 292)
  success      at oklch(44.0% 0.120 148)
  warning      at oklch(46.0% 0.120 60)
  highlight    at oklch(40.0% 0.090 84)
  onAccent     at oklch(98.0% 0.012 252)
}

theme warm {
  # Warm antique linen & kraft-paper canvas with pine-emerald & terracotta-plum
  canvas      at oklch(90.5% 0.040 76)
  brand       at oklch(44.0% 0.145 152)
  warmth      at oklch(83% 0.050 72)
  readingGray at oklch(38% 0.030 64)
  var stepL       = -0.034
  var surfaceDC   =  0.010
  var hoverStep   = -0.045
  var a2HoverStep = -0.040
  var accent2C    =  0.125
  var accent2DH   =  170
  var statusC     =  0.115
  surface1     at oklch(87.1% 0.050 72)
  surface2     at oklch(83.7% 0.050 72)
  border       at oklch(55.0% 0.030 64)
  text         at oklch(22.0% 0.030 64)
  textMuted    at oklch(40.0% 0.030 64)
  link         at oklch(43.0% 0.145 152)
  brandHover   at oklch(39.5% 0.135 152)
  accent2      at oklch(42.0% 0.125 322)
  accent2Hover at oklch(38.0% 0.125 310)
  success      at oklch(41.0% 0.115 148)
  warning      at oklch(43.0% 0.115 60)
  highlight    at oklch(37.0% 0.085 84)
  onAccent     at oklch(98.0% 0.012 152)
}

theme sakura {
  # Cherry-blossom petal-pink canvas with crimson-cherry & matcha jade
  canvas      at oklch(89.5% 0.062 352)
  brand       at oklch(44.0% 0.185 356)
  warmth      at oklch(82% 0.074 350)
  readingGray at oklch(36% 0.036 346)
  var stepL       = -0.034
  var surfaceDC   =  0.012
  var hoverStep   = -0.045
  var a2HoverStep = -0.040
  var accent2C    =  0.115
  var accent2DH   =  166
  var statusC     =  0.115
  surface1     at oklch(86.1% 0.074 350)
  surface2     at oklch(82.7% 0.074 350)
  border       at oklch(53.0% 0.036 346)
  text         at oklch(20.0% 0.036 346)
  textMuted    at oklch(39.0% 0.036 346)
  link         at oklch(43.0% 0.185 356)
  brandHover   at oklch(39.5% 0.170 356)
  accent2      at oklch(41.0% 0.115 162)
  accent2Hover at oklch(37.0% 0.115 150)
  success      at oklch(41.0% 0.115 148)
  warning      at oklch(42.0% 0.115 60)
  highlight    at oklch(36.0% 0.085 84)
  onAccent     at oklch(98.0% 0.012 356)
}

theme oceanic {
  # Luminous sea-glass & coastal lagoon canvas with deep cobalt & tangerine
  canvas      at oklch(89.0% 0.058 216)
  brand       at oklch(43.5% 0.170 252)
  warmth      at oklch(82% 0.070 220)
  readingGray at oklch(36% 0.034 232)
  var stepL       = -0.034
  var surfaceDC   =  0.012
  var hoverStep   = -0.045
  var a2HoverStep = -0.040
  var accent2C    =  0.120
  var accent2DH   =  158
  var statusC     =  0.115
  surface1     at oklch(85.6% 0.070 220)
  surface2     at oklch(82.2% 0.070 220)
  border       at oklch(53.0% 0.034 232)
  text         at oklch(20.0% 0.034 232)
  textMuted    at oklch(39.0% 0.034 232)
  link         at oklch(42.5% 0.170 252)
  brandHover   at oklch(39.0% 0.155 252)
  accent2      at oklch(42.0% 0.120 50)
  accent2Hover at oklch(38.0% 0.120 38)
  success      at oklch(40.0% 0.115 148)
  warning      at oklch(42.0% 0.115 60)
  highlight    at oklch(36.0% 0.085 84)
  onAccent     at oklch(98.0% 0.012 252)
}

theme solarized {
  # Sunlit golden ochre parchment canvas with deep cyan-teal & magenta-rose
  canvas      at oklch(90.5% 0.070 92)
  brand       at oklch(39.0% 0.115 198)
  warmth      at oklch(83% 0.082 88)
  readingGray at oklch(38% 0.032 84)
  var stepL       = -0.034
  var surfaceDC   =  0.012
  var hoverStep   = -0.045
  var a2HoverStep = -0.040
  var accent2C    =  0.125
  var accent2DH   =  152
  var statusC     =  0.115
  surface1     at oklch(87.1% 0.082 88)
  surface2     at oklch(83.7% 0.082 88)
  border       at oklch(54.0% 0.032 84)
  text         at oklch(21.0% 0.032 84)
  textMuted    at oklch(40.0% 0.032 84)
  link         at oklch(39.0% 0.115 198)
  brandHover   at oklch(34.5% 0.105 198)
  accent2      at oklch(42.0% 0.125 350)
  accent2Hover at oklch(38.0% 0.125 338)
  success      at oklch(41.0% 0.115 148)
  warning      at oklch(43.0% 0.115 60)
  highlight    at oklch(37.0% 0.085 84)
  onAccent     at oklch(98.0% 0.012 198)
}

theme lavender {
  # Dreamy wisteria-lilac canvas with royal amethyst & warm olive-gold
  canvas      at oklch(88.5% 0.064 294)
  brand       at oklch(43.0% 0.195 288)
  warmth      at oklch(81% 0.076 292)
  readingGray at oklch(36% 0.038 288)
  var stepL       = -0.034
  var surfaceDC   =  0.012
  var hoverStep   = -0.045
  var a2HoverStep = -0.040
  var accent2C    =  0.095
  var accent2DH   =  164
  var statusC     =  0.115
  surface1     at oklch(85.1% 0.076 292)
  surface2     at oklch(81.7% 0.076 292)
  border       at oklch(53.0% 0.038 288)
  text         at oklch(20.0% 0.038 288)
  textMuted    at oklch(39.0% 0.038 288)
  link         at oklch(42.0% 0.195 288)
  brandHover   at oklch(38.5% 0.180 288)
  accent2      at oklch(41.0% 0.095 92)
  accent2Hover at oklch(37.0% 0.095 80)
  success      at oklch(40.0% 0.115 148)
  warning      at oklch(42.0% 0.115 60)
  highlight    at oklch(36.0% 0.085 84)
  onAccent     at oklch(98.0% 0.012 288)
}

solver gauss-newton iterations 60 tolerance 1e-6`,

  preview: {
    html: `<nav class="bar">
  <span class="brand">ecdc &middot; Studio</span>
  <span class="chip">markov</span>
  <span class="badge ok">WASM</span>
  <span class="badge warn">Order 2</span>
</nav>
<div class="card">
  <h3>Entropy Codec Studio</h3>
  <p>Body text on <code>surface-2</code> with <a href="#">inline links</a>, <span class="muted">muted captions</span>, and <mark>high-surprisal spans</mark>.</p>
  <p><span class="btn">Train Codec &rarr;</span></p>
</div>`,
    css: `body { margin: 0; padding: 20px; font: 14px/1.55 Inter, system-ui, sans-serif; background: var(--color-canvas); color: var(--color-text); }
.bar { display: flex; align-items: center; gap: 10px; padding: 10px 14px; margin-bottom: 14px; border-radius: 10px; background: var(--color-surface-1); border: 1px solid var(--color-border); }
.brand { font-weight: 700; color: var(--color-brand); margin-right: auto; }
.chip { padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; color: var(--color-on-accent); background: var(--color-accent-2); }
.badge { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid var(--color-border); }
.badge.ok { color: var(--color-success); }
.badge.warn { color: var(--color-warning); }
.card { background: var(--color-surface-2); border: 1px solid var(--color-border); border-radius: 12px; padding: 16px; }
h3 { margin: 0 0 8px; }
a { color: var(--color-link); }
.muted { color: var(--color-text-muted); }
mark { background: color-mix(in oklab, var(--color-highlight) 28%, transparent); color: var(--color-highlight); padding: 0 3px; border-radius: 3px; }
.btn { display: inline-block; background: linear-gradient(135deg, var(--color-brand), var(--color-brand-hover)); color: var(--color-on-accent); border-radius: 8px; padding: 6px 14px; font-weight: 600; }`,
  },

  doc: {
    summary: `- **Project:** Entropy Codec Studio (\`web/index.html\`, \`web/docs.html\`, \`web/styles.css\`, \`web/wiki/wiki.css\`)
- **Tokens:** 15 exported OKLCH custom properties (\`--color-*\`)
- **Themes:** 13 standardized themes aligned with Cognotik Tools (\`dark\` default + 6 companion dark themes + 6 companion light themes, with \`@media (prefers-color-scheme: light)\` and \`[data-theme]\` switching)`,
    plumbing: `\`web/themes.css\` is loaded first in \`web/index.html\` and \`web/docs.html\`; \`web/styles.css\` bridges \`[data-theme]\` tokens to the studio variables (\`--bg\`, \`--surface\`, \`--accent\`, etc.).`,
    expected: `Run \`node ../../.themecad/themecad.mjs solve theme.themecad.js --strict --json\` to regenerate \`web/themes.css\` and \`web/theme-manifest.js\` with \`ok: true\` and \`unmetCount: 0\`.`,
  },
};
