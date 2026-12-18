// All inference/export assets are served locally; there are no runtime CDN calls.
import {mkdir, copyFile, readdir, rm} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {dirname, resolve} from 'node:path';
import {spawnSync} from 'node:child_process';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const runtime = resolve(root, 'public/runtime');
// The classifier's documented install step: copies its worker and runtimes, and downloads and
// verifies its pinned models. Models that are already installed and verified are skipped.
const installed = spawnSync(resolve(root, 'node_modules/.bin/tennis-shot-classifier'),
  ['install-runtime', resolve(runtime, 'tennis-shot-classifier')], {cwd: root, stdio: 'inherit'});
if (installed.error || installed.status !== 0) throw new Error('Classifier setup failed. Run npm ci, then npm run setup.');
const destination = resolve(runtime, 'ffmpeg');
await mkdir(destination, {recursive: true});
const ffmpeg = resolve(root, 'node_modules/@ffmpeg/core/dist/esm');
for (const name of await readdir(ffmpeg)) {
  if (/\.(wasm|js)$/.test(name)) await copyFile(resolve(ffmpeg, name), resolve(destination, name));
}
// Remove generated assets belonging to retired browser classifiers.
for (const name of ['tflite', 'tennis-rnn', 'tennis-worker.js', 'vision', 'pose-worker.js', 'pose_landmarker_lite.task']) {
  await rm(resolve(runtime, name), {recursive: true, force: true});
}
console.log('Shot classifier and video export assets are ready.');
