const API_BASE = '/api';

export async function predictText(text) {
  const res = await fetch(`${API_BASE}/predict/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(res.statusText);
  return res.json();
}

export async function predictImage(file) {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API_BASE}/predict/image`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(res.statusText);
  return res.json();
}

export async function predictMultimodal({ text, image }) {
  const form = new FormData();
  if (text) form.append('text', text);
  if (image) form.append('image', image);
  const res = await fetch(`${API_BASE}/predict/multimodal`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(res.statusText);
  return res.json();
}

export async function getHistory() {
  const res = await fetch(`${API_BASE}/history`);
  if (!res.ok) throw new Error(res.statusText);
  return res.json();
}

export async function health() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(res.statusText);
  return res.json();
}
