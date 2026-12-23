#!/usr/bin/env node

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUTPUT_PATH = path.join(__dirname, '..', '..', 'docs', 'architecture-overview.svg');

// The authored execution map is the canonical architecture-overview layout.
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="700" viewBox="0 0 1400 700">
  <defs>
    <style>
      text { font-family: "Space Grotesk", "Azeret Mono", "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif; fill: #000000; }
      .title { font-size: 44px; font-weight: 900; letter-spacing: -1px; }
      .eyebrow { font-size: 13px; font-weight: 850; letter-spacing: 4px; fill: #000000; }
      .node-title { font-size: 24px; font-weight: 850; }
      .node-text { font-size: 16px; font-weight: 650; fill: #000000; }
      .mono { font-family: "Azeret Mono", "IBM Plex Mono", Menlo, Consolas, monospace; font-size: 14px; font-weight: 750; fill: #000000; }
      .chip { font-size: 14px; font-weight: 850; letter-spacing: 3px; }
    </style>
    <marker id="arrow" markerWidth="14" markerHeight="14" refX="11" refY="7" orient="auto">
      <path d="M1 1 L13 7 L1 13 Z" fill="#000000"/>
    </marker>
  </defs>

  <rect width="1400" height="700" fill="#ffffff"/>
  <rect x="36" y="36" width="1328" height="628" rx="32" fill="#ffffff" opacity="0.78"/>
  <rect x="36" y="36" width="1328" height="628" rx="32" fill="none" stroke="#000000" stroke-width="2"/>

  <text x="86" y="104" class="eyebrow">DOPPLER</text>
  <text x="86" y="154" class="title">Execution map</text>
  <text x="86" y="190" class="node-text">Model data stays explicit; backend lanes stay visible.</text>

  <g transform="translate(86 254)">
    <rect x="0" y="0" width="330" height="248" rx="24" fill="#ffffff" stroke="#000000" stroke-width="2"/>
    <text x="32" y="52" class="eyebrow">LOAD</text>
    <text x="32" y="91" class="node-title">Model graph</text>
    <text x="32" y="128" class="node-text">RDRR shards</text>
    <text x="32" y="158" class="node-text">typed weights</text>
    <text x="32" y="188" class="node-text">kernel policy</text>
    <rect x="32" y="204" width="128" height="28" rx="14" fill="#000000"/>
    <text x="96" y="224" text-anchor="middle" class="mono" style="fill:#ffffff">manifest</text>
  </g>

  <g transform="translate(536 222)">
    <rect x="0" y="0" width="328" height="312" rx="28" fill="#000000"/>
    <rect x="18" y="18" width="292" height="276" rx="22" fill="#ffffff"/>
    <path d="M70 254c54-68 134-68 188 0" fill="none" stroke="#000000" stroke-width="16" stroke-linecap="round"/>
    <path d="M70 254c54-68 134-68 188 0" fill="none" stroke="#673ab7" stroke-width="7" stroke-linecap="round"/>
    <text x="164" y="72" text-anchor="middle" class="eyebrow">CONTRACT</text>
    <text x="164" y="116" text-anchor="middle" class="node-title">WebGPU</text>
    <text x="164" y="148" text-anchor="middle" class="node-text">buffers + WGSL kernels</text>
    <circle cx="70" cy="254" r="14" fill="#c62828" stroke="#000000" stroke-width="2"/>
    <circle cx="164" cy="203" r="14" fill="#174ea6" stroke="#000000" stroke-width="2"/>
    <circle cx="258" cy="254" r="14" fill="#673ab7" stroke="#000000" stroke-width="2"/>
  </g>

  <g transform="translate(984 254)">
    <rect x="0" y="0" width="330" height="248" rx="24" fill="#ffffff" stroke="#000000" stroke-width="2"/>
    <text x="32" y="52" class="eyebrow">BACKENDS</text>
    <text x="32" y="91" class="node-title">Native lanes</text>
    <rect x="32" y="124" width="118" height="38" rx="19" fill="#000000"/>
    <text x="91" y="149" text-anchor="middle" class="chip" style="fill:#ffffff">METAL</text>
    <rect x="166" y="124" width="132" height="38" rx="19" fill="#ffffff" stroke="#000000" stroke-width="2"/>
    <text x="232" y="149" text-anchor="middle" class="chip">VULKAN</text>
    <text x="32" y="202" class="node-text">same graph boundary</text>
    <text x="32" y="228" class="node-text">separate hardware path</text>
  </g>

  <path d="M416 378H526" stroke="#000000" stroke-width="3" marker-end="url(#arrow)"/>
  <path d="M864 378H974" stroke="#000000" stroke-width="3" marker-end="url(#arrow)"/>
  <path d="M416 238C500 180 900 180 984 238" fill="none" stroke="#673ab7" stroke-width="3" stroke-dasharray="9 7" stroke-linecap="round"/>
  <text x="700" y="181" text-anchor="middle" class="mono">config in, receipts out</text>
</svg>`;

if (process.argv.includes('--check')) {
  if (fs.readFileSync(OUTPUT_PATH, 'utf8') !== `${svg}\n`) {
    throw new Error('stale architecture overview; run generate-architecture-overview-svg.js');
  }
} else {
  fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });
  fs.writeFileSync(OUTPUT_PATH, `${svg}\n`, 'utf-8');
  console.log(`wrote ${OUTPUT_PATH}`);
}
