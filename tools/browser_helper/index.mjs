import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const WORKSPACE_DIR = process.env.ASMB_WORKSPACE_DIR;
const MOCK_BASE_URL = process.env.ASMB_MOCK_BASE_URL || '';
const CHROME_PATH = process.env.ASMB_CHROME_PATH || '/usr/bin/google-chrome-stable';

if (!WORKSPACE_DIR) {
  console.error('Missing ASMB_WORKSPACE_DIR');
  process.exit(2);
}

const REAL_WORKSPACE = fs.realpathSync(WORKSPACE_DIR);

function isInsideWorkspace(candidatePath) {
  const realTarget = fs.realpathSync(candidatePath);
  return realTarget === REAL_WORKSPACE || realTarget.startsWith(REAL_WORKSPACE + path.sep);
}

function resolveTargetUrl(rawTarget) {
  if (!rawTarget || typeof rawTarget !== 'string') {
    throw new Error('Target URL/path must be a non-empty string');
  }
  const trimmed = rawTarget.trim();
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    if (!trimmed.startsWith('http://mock.local/')) {
      throw new Error(`Blocked external URL '${trimmed}': only http://mock.local/... or workspace files are allowed`);
    }
    return trimmed;
  }
  if (trimmed.startsWith('file://')) {
    const p = fileURLToPath(trimmed);
    if (!isInsideWorkspace(p)) {
      throw new Error(`Blocked file URL outside workspace: ${trimmed}`);
    }
    return pathToFileURL(fs.realpathSync(p)).toString();
  }
  if (path.isAbsolute(trimmed)) {
    throw new Error(`Workspace path must be relative: ${trimmed}`);
  }
  const candidate = path.resolve(REAL_WORKSPACE, trimmed);
  if (!fs.existsSync(candidate)) {
    throw new Error(`Workspace HTML file not found: ${trimmed}`);
  }
  if (!isInsideWorkspace(candidate)) {
    throw new Error(`Workspace path escapes sandbox: ${trimmed}`);
  }
  return pathToFileURL(fs.realpathSync(candidate)).toString();
}

const browser = await chromium.launch({
  executablePath: CHROME_PATH,
  headless: true,
  args: [
    '--no-sandbox',
    '--disable-dev-shm-usage',
    '--disable-gpu',
    '--no-first-run',
    '--disable-background-networking',
  ],
});

const context = await browser.newContext();
const page = await context.newPage();

await page.route('**/*', async (route) => {
  const reqUrl = route.request().url();
  if (reqUrl === 'about:blank' || reqUrl.startsWith('data:') || reqUrl.startsWith('blob:')) {
    return route.continue();
  }
  if (reqUrl.startsWith('http://mock.local/')) {
    if (!MOCK_BASE_URL) {
      return route.abort('failed');
    }
    try {
      const parsed = new URL(reqUrl);
      const target = `${MOCK_BASE_URL.replace(/\/$/, '')}${parsed.pathname}${parsed.search}`;
      const resp = await fetch(target);
      const body = Buffer.from(await resp.arrayBuffer());
      const headers = {};
      const ct = resp.headers.get('content-type');
      if (ct) headers['content-type'] = ct;
      return route.fulfill({
        status: resp.status,
        headers,
        body,
      });
    } catch {
      return route.abort('failed');
    }
  }
  if (reqUrl.startsWith('file://')) {
    try {
      const p = fileURLToPath(reqUrl);
      if (fs.existsSync(p) && isInsideWorkspace(p)) {
        return route.continue();
      }
    } catch {
      // fall through to abort
    }
    return route.abort('blockedbyclient');
  }
  return route.abort('blockedbyclient');
});

async function handleRequest(req) {
  const action = req.action;
  if (action === 'close') {
    await browser.close();
    return { ok: true, output: 'closed' };
  }
  if (action === 'goto') {
    const resolved = resolveTargetUrl(req.url);
    await page.goto(resolved, { waitUntil: 'domcontentloaded', timeout: 15000 });
    const title = await page.title();
    return { ok: true, output: `Navigated to ${req.url} (title: ${title})`, url: page.url(), title };
  }
  if (action === 'click') {
    if (!req.selector) throw new Error("'click' requires selector");
    await page.locator(req.selector).first().click({ timeout: 10000 });
    return { ok: true, output: `Clicked ${req.selector}` };
  }
  if (action === 'fill') {
    if (!req.selector) throw new Error("'fill' requires selector");
    const val = req.value ?? '';
    await page.locator(req.selector).first().fill(String(val), { timeout: 10000 });
    return { ok: true, output: `Filled ${req.selector}` };
  }
  if (action === 'text') {
    const sel = req.selector || 'body';
    const txt = await page.locator(sel).first().innerText({ timeout: 10000 });
    return { ok: true, output: txt };
  }
  if (action === 'list_elements') {
    const sel = req.selector || 'a, button, input, select, textarea, [role="button"], [role="tab"], [data-tab]';
    const items = await page.evaluate((query) => {
      const nodes = Array.from(document.querySelectorAll(query));
      return nodes.slice(0, 80).map((el, idx) => {
        const tag = el.tagName.toLowerCase();
        const id = el.id ? `#${el.id}` : '';
        const cls = el.className && typeof el.className === 'string'
          ? '.' + el.className.trim().split(/\s+/).filter(Boolean).slice(0, 2).join('.')
          : '';
        const text = (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ').slice(0, 80);
        const type = el.getAttribute('type') || '';
        return { index: idx, tag, selector: id || `${tag}${cls}`, text, type };
      });
    }, sel);
    return { ok: true, output: JSON.stringify(items, null, 2) };
  }
  if (action === 'eval_dom') {
    if (!req.value) throw new Error("'eval_dom' requires value (JS expression)");
    const result = await page.evaluate(({ selector, expr }) => {
      const el = selector ? document.querySelector(selector) : document;
      let fn;
      try {
        fn = new Function('el', 'document', `return (${expr});`);
      } catch {
        fn = new Function('el', 'document', expr);
      }
      const val = fn(el, document);
      return typeof val === 'function' ? val(el, document) : val;
    }, { selector: req.selector || null, expr: req.value });
    return { ok: true, output: JSON.stringify(result ?? null) };
  }
  if (action === 'dom_check_exists') {
    const resolved = resolveTargetUrl(req.target);
    await page.goto(resolved, { waitUntil: 'domcontentloaded', timeout: 15000 });
    const count = await page.locator(req.selector).count();
    return {
      ok: count > 0,
      output: count > 0
        ? `Selector '${req.selector}' matched ${count} element(s)`
        : `Selector '${req.selector}' not found in ${req.target}`,
    };
  }
  if (action === 'dom_check_text') {
    const resolved = resolveTargetUrl(req.target);
    await page.goto(resolved, { waitUntil: 'domcontentloaded', timeout: 15000 });
    const loc = page.locator(req.selector);
    const count = await loc.count();
    if (count === 0) {
      return { ok: false, output: `Selector '${req.selector}' not found in ${req.target}` };
    }
    const text = await loc.first().innerText({ timeout: 5000 });
    const expected = String(req.expected_substring ?? '');
    const matched = text.includes(expected);
    return {
      ok: matched,
      output: matched
        ? `Selector '${req.selector}' text contains '${expected}'`
        : `Selector '${req.selector}' text did not contain '${expected}' (got: ${text.slice(0, 120)})`,
    };
  }
  throw new Error(`Unknown browser action '${action}'`);
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  const trimmed = line.trim();
  if (!trimmed) continue;
  let resp;
  try {
    const req = JSON.parse(trimmed);
    resp = await handleRequest(req);
    process.stdout.write(JSON.stringify(resp) + '\n');
    if (req.action === 'close') {
      break;
    }
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: err?.message || String(err) }) + '\n');
  }
}
try {
  await browser.close();
} catch {
  // ignore
}
