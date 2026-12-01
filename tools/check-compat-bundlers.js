#!/usr/bin/env node
/**
 * Release check: verify that `dopplerx/compat` bundles cleanly with default
 * esbuild and default Vite when installed from an exact `npm pack` tarball in a
 * clean consumer project, and that both bundles import in Chromium with exact
 * export name-and-type parity against Node.
 *
 * Usage:
 *   node tools/check-compat-bundlers.js
 *   node tools/check-compat-bundlers.js --consumer /path/to/installed/consumer
 */
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';
import { chromium } from 'playwright';
import { build as viteBuild } from 'vite';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function runChecked(command, args, cwd) {
  const result = spawnSync(command, args, {
    cwd,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  if (result.status !== 0) {
    throw new Error(
      `${command} ${args.join(' ')} failed:\n${result.stderr || result.stdout || `exit ${result.status ?? 1}`}`
    );
  }
  return result.stdout;
}

function parseConsumerArg(argv) {
  const idx = argv.indexOf('--consumer');
  if (idx !== -1 && argv[idx + 1]) {
    return path.resolve(argv[idx + 1]);
  }
  return null;
}

function createCleanConsumer(tempRoot) {
  const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
  const packOut = runChecked(npmCmd, ['pack', '--silent', '--pack-destination', tempRoot], ROOT_DIR).trim();
  const tarballName = packOut.split('\n').pop().trim();
  const tarballPath = path.join(tempRoot, tarballName);
  const consumerDir = path.join(tempRoot, 'consumer');
  fs.mkdirSync(consumerDir, { recursive: true });
  fs.writeFileSync(
    path.join(consumerDir, 'package.json'),
    `${JSON.stringify({ private: true, type: 'module' }, null, 2)}\n`,
    'utf8'
  );
  runChecked(
    npmCmd,
    ['install', tarballPath, '--ignore-scripts', '--omit=optional', '--no-audit', '--no-fund'],
    consumerDir
  );
  return consumerDir;
}

async function verifyBundledImport(browser, outDir, nodeExports) {
  const server = http.createServer((req, res) => {
    const filePath = path.join(outDir, req.url.slice(1));
    if (req.url === '/') {
      res.setHeader('content-type', 'text/html');
      res.end('<!doctype html><link rel="icon" href="data:,">');
    } else if (req.url === '/favicon.ico') {
      res.statusCode = 204;
      res.end();
    } else if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      res.setHeader('content-type', 'text/javascript');
      res.end(fs.readFileSync(filePath));
    } else {
      notFoundPaths.push(req.url);
      res.statusCode = 404;
      res.end();
    }
  });
  const notFoundPaths = [];
  server.listen(0, '127.0.0.1');
  await new Promise((resolve) => server.once('listening', resolve));
  const page = await browser.newPage();
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));
  try {
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const { browserExports, registries } = await page.evaluate(async () => {
      await import('/bundle.js');
      return {
        browserExports: globalThis.__compatExports,
        registries: globalThis.__compatRegistries,
      };
    });
    assert.deepEqual(pageErrors, [], `Unexpected page errors: ${pageErrors.join('; ')}`);
    assert.deepEqual(notFoundPaths, [], `Bundled browser runtime attempted unbundled asset fetches: ${notFoundPaths.join(', ')}`);
    assert.deepEqual(browserExports, nodeExports, 'Bundled browser exports differ from Node exports');
    assert.ok(registries.quickstartCount > 0, 'Quickstart registry must resolve non-empty model list in bundle');
    assert.equal(registries.hasGeluKernel, true, 'Kernel registry must resolve gelu config in bundle');
    return { count: browserExports.length, registries };
  } finally {
    await page.close();
    server.close();
  }
}

async function launchBrowser() {
  try {
    return await chromium.launch({ args: ['--disable-gpu'] });
  } catch (error) {
    if (!String(error?.message || '').includes("Executable doesn't exist")) {
      throw error;
    }
    return await chromium.launch({ channel: 'chrome', args: ['--disable-gpu'] });
  }
}

async function main() {
  const existingConsumer = parseConsumerArg(process.argv.slice(2));
  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'doppler-compat-bundlers-'));
  const consumerDir = existingConsumer ?? createCleanConsumer(tempRoot);
  const pkg = JSON.parse(fs.readFileSync(path.join(consumerDir, 'node_modules/dopplerx/package.json'), 'utf8'));
  const nodeScript = "import * as m from 'dopplerx/compat'; console.log(JSON.stringify(Object.keys(m).sort().map((k) => [k, typeof m[k]])));";
  const nodeExports = JSON.parse(
    execFileSync(process.execPath, ['--input-type=module', '-e', nodeScript], {
      cwd: consumerDir,
      encoding: 'utf8',
    }).trim().split('\n').pop()
  );

  const entryPath = path.join(consumerDir, '.compat-bundler-entry.mjs');
  fs.writeFileSync(
    entryPath,
    [
      "import * as m from 'dopplerx/compat';",
      "import { createKernelRegistry } from 'dopplerx/tooling/runtime';",
      "const quickstart = await m.doppler.listModels();",
      "const kernels = createKernelRegistry();",
      "globalThis.__compatExports = Object.keys(m).sort().map((k) => [k, typeof m[k]]);",
      "globalThis.__compatRegistries = {",
      "  quickstartCount: quickstart.length,",
      "  hasGeluKernel: Boolean(kernels.getKernelConfig('gelu', 'gelu')),",
      "};",
    ].join('\n') + '\n',
    'utf8'
  );

  const browser = await launchBrowser();
  try {
    const esbuildOut = path.join(tempRoot, 'esbuild');
    fs.mkdirSync(esbuildOut, { recursive: true });
    await esbuild.build({
      entryPoints: [entryPath],
      bundle: true,
      format: 'esm',
      platform: 'browser',
      outfile: path.join(esbuildOut, 'bundle.js'),
      logLevel: 'silent',
    });
    const esbuildResult = await verifyBundledImport(browser, esbuildOut, nodeExports);

    const viteOut = path.join(tempRoot, 'vite');
    fs.mkdirSync(viteOut, { recursive: true });
    await viteBuild({
      root: consumerDir,
      configFile: false,
      publicDir: false,
      logLevel: 'silent',
      build: {
        outDir: viteOut,
        emptyOutDir: false,
        minify: false,
        lib: {
          entry: entryPath,
          formats: ['es'],
          fileName: () => 'bundle.js',
        },
      },
    });
    const viteResult = await verifyBundledImport(browser, viteOut, nodeExports);

    console.log(JSON.stringify({
      version: pkg.version,
      node: nodeExports.length,
      esbuild: { ...esbuildResult, sameNamesAndTypes: true },
      vite: { ...viteResult, sameNamesAndTypes: true },
    }));
  } finally {
    await browser.close();
    fs.rmSync(entryPath, { force: true });
    fs.rmSync(tempRoot, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack : String(error));
  process.exitCode = 1;
});
