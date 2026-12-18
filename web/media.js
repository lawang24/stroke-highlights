import { analyzeVideo as analyzeShots, preloadRuntime } from 'tennis-shot-classifier';
import { shotsToEvents } from './detection.js';

const base = new URL(import.meta.env.BASE_URL, location.href).href;
// Filled by `tennis-shot-classifier install-runtime` during npm run setup.
const runtimeUrl = `${base}runtime/tennis-shot-classifier/`;
const abortError = () => new DOMException('Cancelled', 'AbortError');

export function waitForMedia(video, event, signal, trigger) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      video.removeEventListener(event, done);
      video.removeEventListener('error', failed);
      signal?.removeEventListener('abort', aborted);
    };
    const done = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new Error('This browser cannot decode the video. Try an H.264 MP4 or a WebM file.')); };
    const aborted = () => { cleanup(); reject(abortError()); };
    const timer = setTimeout(() => { cleanup(); reject(new Error('Video decoding timed out. Try a shorter MP4 clip.')); }, 30000);
    video.addEventListener(event, done, { once: true });
    video.addEventListener('error', failed, { once: true });
    signal?.addEventListener('abort', aborted, { once: true });
    if (signal?.aborted) return aborted();
    try { trigger?.(); } catch (error) { cleanup(); reject(error); }
  });
}

export function preloadClassifier() { preloadRuntime({ runtimeUrl }); }

export async function analyzeVideo(file, options, signal, progress) {
  const result = await analyzeShots(file, {
    runtimeUrl, signal, leftHanded: options.handedness === 'left', mirrored: options.mirrored,
    onProgress: ({ message, percent }) => progress(message, percent),
  });
  return shotsToEvents(result, options);
}

export async function exportReel(file, ranges, signal, progress) {
  if (!ranges.length) throw new Error('Include at least one shot before compiling.');
  const { FFmpeg } = await import('@ffmpeg/ffmpeg');
  if (signal.aborted) throw abortError();
  const ffmpeg = new FFmpeg();
  const stop = () => ffmpeg.terminate();
  signal.addEventListener('abort', stop, { once: true });
  let lastLog = '';
  ffmpeg.on('log', ({ message }) => { lastLog = message; });
  const exec = async (args) => {
    if (signal.aborted) throw abortError();
    if (await ffmpeg.exec(args) !== 0) throw new Error(`Video export failed. Try a shorter clip. ${lastLog}`);
  };
  try {
    progress('Loading local video compiler…', 0);
    await ffmpeg.load({ coreURL: `${base}runtime/ffmpeg/ffmpeg-core.js`, wasmURL: `${base}runtime/ffmpeg/ffmpeg-core.wasm` });
    if (signal.aborted) throw abortError();
    progress('Opening your video in local memory…', 2);
    // WORKERFS reads the File without duplicating the entire source in WASM memory.
    await ffmpeg.createDir('/input');
    await ffmpeg.mount('WORKERFS', { files: [new File([file], 'source')] }, '/input');
    const parts = [];
    for (const [index, [start, end]] of ranges.entries()) {
      progress(`Compiling excerpt ${index + 1} of ${ranges.length}…`, 5 + index / ranges.length * 85);
      const part = `part-${index}.mp4`;
      await exec(['-ss', String(start), '-i', '/input/source', '-t', String(end - start),
        '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1,fps=30',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p', '-threads', '1',
        '-c:a', 'aac', '-af', 'asetpts=PTS-STARTPTS', '-avoid_negative_ts', 'make_zero', part]);
      parts.push(`file '${part}'`);
    }
    progress('Joining your highlights…', 92);
    await ffmpeg.writeFile('clips.txt', new TextEncoder().encode(parts.join('\n')));
    await exec(['-f', 'concat', '-safe', '1', '-i', 'clips.txt', '-vf', 'fps=30:start_time=0',
      '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '1',
      '-c:a', 'copy', '-movflags', '+faststart', 'reel.mp4']);
    const data = await ffmpeg.readFile('reel.mp4');
    return new Blob([data], { type: 'video/mp4' });
  } finally {
    signal.removeEventListener('abort', stop);
    ffmpeg.terminate();
  }
}
