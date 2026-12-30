import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const index = process.argv[2];
assert.ok(index, 'Provide the generated index.html path or URL');
const url = /^https?:\/\//.test(index) ? new URL(index) : pathToFileURL(resolve(index));
const chrome = process.env.CHROME_BIN ?? (process.platform === 'darwin'
    ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
const profile = mkdtempSync(join(tmpdir(), 'rx7-browser-'));
const child = spawn(chrome, [
    '--headless', '--no-first-run', '--disable-extensions', '--disable-background-networking',
    '--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--remote-debugging-port=0',
    '--user-data-dir=' + profile, 'about:blank',
], { stdio: 'ignore' });
let startError;
child.on('error', error => { startError = error; });

async function until(check, caption, timeoutMs = 20000) {
    const stop = Date.now() + timeoutMs;
    while (Date.now() < stop) {
        if (startError) throw startError;
        const result = await check();
        if (result) return result;
        await delay(100);
    }
    throw new Error(caption);
}

let ws;
try {
    const portFile = join(profile, 'DevToolsActivePort');
    await until(() => existsSync(portFile), 'Chrome has no headless debugging port');
    const port = readFileSync(portFile, 'utf8').split('\n')[0];
    const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(5000) })).json();
    ws = new WebSocket(tabs[0].webSocketDebuggerUrl);
    await new Promise((ready, fail) => {
        ws.addEventListener('open', ready, { once: true });
        ws.addEventListener('error', fail, { once: true });
    });
    const requests = new Map();
    const errors = [];
    let sequence = 0;
    ws.addEventListener('message', ({ data }) => {
        const message = JSON.parse(data);
        if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
        const request = requests.get(message.id);
        if (!request) return;
        clearTimeout(request.timer);
        requests.delete(message.id);
        if (message.error) request.reject(message.error);
        else request.accept(message.result);
    });
    const call = (method, params = {}, timeoutMs = 20000) => new Promise((accept, reject) => {
        const id = ++sequence;
        const timer = setTimeout(() => reject(new Error(`${method} timed out`)), timeoutMs);
        requests.set(id, { accept, reject, timer });
        ws.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async expression => {
        const result = await call('Runtime.evaluate', { expression, returnByValue: true });
        assert.ok(!result.exceptionDetails, JSON.stringify(result.exceptionDetails));
        return result.result.value;
    };
    const click = async selector => {
        const [x, y] = await evaluate(`(() => {
            const element = document.querySelector(${JSON.stringify(selector)});
            element.scrollIntoView({block: 'center'});
            const box = element.getBoundingClientRect();
            return [box.left + box.width / 2, box.top + box.height / 2];
        })()`);
        await call('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
        await call('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
    };
    const key = (type, key, code, windowsVirtualKeyCode) =>
        call('Input.dispatchKeyEvent', { type, key, code, windowsVirtualKeyCode });
    const frame = async () => {
        const [x, y, width, height] = await evaluate(`(() => {
            const rect = document.getElementById('canvas').getBoundingClientRect();
            return [rect.x + rect.width * .2, rect.y + rect.height * .16 + scrollY, rect.width * .6, rect.height * .56];
        })()`);
        // Software WebGL (SwiftShader) frame captures can take much longer than DOM commands.
        return (await call('Page.captureScreenshot',
            { format: 'png', clip: { x, y, width, height, scale: 1 } }, 60000)).data;
    };

    await call('Runtime.enable');
    await call('Page.enable');
    if (url.protocol === 'file:') {
        await call('Network.enable');
        await call('Network.emulateNetworkConditions', {
            offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0,
        });
    }
    await call('Emulation.setDeviceMetricsOverride', { width: 1280, height: 860, deviceScaleFactor: 1, mobile: false });
    await call('Page.navigate', { url: url.href });
    await until(() => evaluate("document.querySelector('.launch')?.getAttribute('href') === 'play.html'"),
        'The site has no bundled game link');
    await until(() => evaluate("getComputedStyle(document.querySelector('.hero')).display === 'grid'"),
        'The home page stylesheet did not load');
    const previews = await evaluate("Array.from(document.querySelectorAll('.floor-picker input'), el => el.value)");
    assert.equal(new Set(previews).size, 7, 'Expected a distinct picture for each garage floor');
    await evaluate("document.querySelector('.floor-picker input:checked').focus()");
    for (const source of previews) {
        await until(() => evaluate(`(() => {
            const photo = document.getElementById('course-photo');
            return document.activeElement.value === ${JSON.stringify(source)} && photo.complete &&
                photo.naturalWidth > 0 && photo.currentSrc.endsWith('/' + document.activeElement.value);
        })()`), 'Keyboard preview failed for ' + source);
        await key('keyDown', 'ArrowRight', 'ArrowRight', 39);
        await key('keyUp', 'ArrowRight', 'ArrowRight', 39);
    }
    const guide = await evaluate("document.querySelector('a[href=\"docs/BUILDING.html\"]').href");
    await call('Page.navigate', { url: guide });
    await until(() => evaluate("document.querySelector('main h1')?.textContent === 'Building RX-7 Drift'"),
        'The build guide did not render as HTML');
    await call('Page.navigate', { url: url.href });
    await until(() => evaluate("document.querySelector('.launch')?.getAttribute('href') === 'play.html'"),
        'The home page did not reload');
    await click('.launch');
    await until(() => evaluate("document.getElementById('start')?.disabled === false"), 'WebAssembly did not load');
    await click('#start');
    await until(() => evaluate("document.getElementById('entry')?.hidden && !!document.getElementById('canvas').getContext('webgl2')"),
        'The browser did not start the WebGL 2 game');
    const spawnFrame = await until(async () => {
        const png = await frame();
        return png.length > 25000 && png;
    }, 'The game canvas stayed blank', 90000);
    await key('keyDown', 'w', 'KeyW', 87);
    await delay(1800);
    await key('keyUp', 'w', 'KeyW', 87);
    const drivingFrame = await frame();
    assert.notEqual(drivingFrame, spawnFrame, 'Throttle did not change the scene');
    await key('keyDown', 'n', 'KeyN', 78);
    await key('keyUp', 'n', 'KeyN', 78);
    await until(async () => {
        const png = await frame();
        return png.length > 25000 && png !== drivingFrame;
    }, 'The course switch did not draw a new scene', 90000);
    assert.equal(await evaluate("document.getElementById('entry').hidden"), true, 'The browser surfaced a game error');
    assert.deepEqual(errors, []);
    console.log(`Verified seven floor previews, rendered docs, embedded WebAssembly, throttle and course switching from ${url.href}`);
} finally {
    ws?.close();
    if (child.exitCode === null && child.signalCode === null && !startError) {
        child.kill();
        await Promise.race([
            new Promise(resolve => child.once('exit', resolve)),
            delay(5000),
        ]);
        if (child.exitCode === null && child.signalCode === null) {
            child.kill('SIGKILL');
            await new Promise(resolve => {
                if (child.exitCode !== null || child.signalCode !== null) resolve();
                else child.once('exit', resolve);
            });
        }
    }
    // Chromium helper processes may still flush profile files briefly after the main process exits.
    await delay(250);
    try {
        rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
    } catch {
        // Temporary profile cleanup is best effort; the smoke-test result is already determined.
    }
}
