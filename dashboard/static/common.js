// Helpers shared by the Generate and History pages.
const $ = id => document.getElementById(id);
const ENGINE_NAMES = { voxcpm: 'VoxCPM', sarvam: 'Sarvam v3', sarvam_v4: 'Sarvam v4 Flash', upload: 'Uploaded audio' };

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function api(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`);
  return data;
}

const isActive = job => ['queued', 'voice', 'waiting_gpu', 'running'].includes(job.status);
const statusClass = job => job.status === 'completed' ? 'ok' : job.status === 'failed' ? 'err' : 'warn';
const statusLabel = job => job.status === 'running' ? `${job.progress || 0}%` : String(job.status).replace('_', ' ');

function voiceLabel(job) {
  if (!job.engine) return job.audio_name || '-';
  if (job.engine === 'upload') return `Upload: ${job.audio_name}`;
  const parts = [ENGINE_NAMES[job.engine] || job.engine, job.language];
  if (job.voice) parts.push(job.voice);
  if (job.engine === 'voxcpm') parts.push(`${job.emotion}, ${job.steps} steps`);
  return parts.join(' · ');
}

function tookSeconds(job) {
  if (!job.created_at || !job.completed_at) return null;
  return Math.round((new Date(job.completed_at) - new Date(job.created_at)) / 1000);
}

function duration(seconds) {
  if (seconds === null || seconds === undefined) return '-';
  const s = Math.round(seconds);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
}
