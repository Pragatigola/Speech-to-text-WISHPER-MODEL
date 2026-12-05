import { useEffect, useRef, useState } from 'react';

function downsample(buf, inRate, outRate) {
  if (inRate === outRate) return buf;
  const ratio = inRate / outRate;
  const len = Math.floor(buf.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), buf.length);
    let sum = 0, c = 0;
    for (let j = start; j < end; j++) { sum += buf[j]; c++; }
    out[i] = c ? sum / c : 0;
  }
  return out;
}

function toInt16(float32) {
  const out = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out.buffer;
}

export default function App() {
  const [recording, setRecording] = useState(false);
  const [finalText, setFinalText] = useState('');
  const [interim, setInterim] = useState('');
  const [error, setError] = useState('');
  const [items, setItems] = useState([]);
  const [editId, setEditId] = useState(null);
  const [editText, setEditText] = useState('');
  const [manual, setManual] = useState('');

  const wsRef = useRef(null);
  const ctxRef = useRef(null);
  const streamRef = useRef(null);
  const finalsRef = useRef([]);

  async function load() {
    const res = await fetch('/api/transcriptions');
    if (res.ok) setItems(await res.json());
  }
  useEffect(() => { load(); }, []);

  function cleanupAudio() {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (ctxRef.current && ctxRef.current.state !== 'closed') ctxRef.current.close();
    ctxRef.current = null;
  }

  async function start() {
    setError(''); setFinalText(''); setInterim('');
    finalsRef.current = [];
    try {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const apiBase = import.meta.env.VITE_API_URL;
       const wsUrl = apiBase
         ? apiBase.replace(/^http/, 'ws') + '/ws/transcribe'   // https://… → wss://…
        : `${proto}://${location.host}/ws/transcribe`;          // local dev fallback
    const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      await new Promise((resolve, reject) => {
        ws.onopen = resolve;
        ws.onerror = () => reject(new Error('Could not connect to server'));
      });

      ws.onmessage = (e) => {
        let msg;
        try { msg = JSON.parse(e.data); } catch { return; }
        if (msg.error) { setError(msg.error); return; }
        if (msg.type === 'final' && msg.text) {
          finalsRef.current.push(msg.text);
          setFinalText(finalsRef.current.join(' '));
          setInterim('');
        } else if (msg.type === 'interim') {
          setInterim(msg.text || '');
        }
      };

      ws.onclose = async () => {
        cleanupAudio();
        setRecording(false);
        setInterim('');
        const text = finalsRef.current.join(' ').trim();
        if (text) {
          await fetch('/api/transcriptions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
          });
          load();
        }
      };

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      streamRef.current = stream;

      const ctx = new AudioContext();
      ctxRef.current = ctx;
      await ctx.audioWorklet.addModule('/pcm-processor.js');
      const source = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, 'pcm-processor');
      node.port.onmessage = (e) => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(toInt16(downsample(e.data, ctx.sampleRate, 16000)));
        }
      };
      const mute = ctx.createGain();
      mute.gain.value = 0;
      source.connect(node);
      node.connect(mute);
      mute.connect(ctx.destination);

      setRecording(true);
    } catch (err) {
      setError(err.message || 'Failed to start');
      wsRef.current?.close();
      cleanupAudio();
    }
  }

  function stop() {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send('stop');
      // the server transcribes the last sentence, sends it, then closes the socket itself
      setTimeout(() => { if (ws.readyState === WebSocket.OPEN) ws.close(); }, 30000);
    }
  }

  async function saveEdit(id) {
    await fetch(`/api/transcriptions/${id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: editText }),
    });
    setEditId(null);
    load();
  }

  async function remove(id) {
    if (!confirm('Delete this transcription?')) return;
    await fetch(`/api/transcriptions/${id}`, { method: 'DELETE' });
    load();
  }

  async function addManual() {
    if (!manual.trim()) return;
    await fetch('/api/transcriptions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: manual }),
    });
    setManual('');
    load();
  }

  return (
    <div className="container">
      <h1>Speech to Text (Hindi + English)</h1>

      <div className="card">
        <button className={recording ? 'btn stop' : 'btn start'} onClick={recording ? stop : start}>
          {recording ? '■ Stop & Save' : '🎤 Start Speaking'}
        </button>
        {error && <p className="error">{error}</p>}
        <div className="live" lang="hi">
          {finalText}
          <span className="interim"> {interim}</span>
          {!finalText && !interim && <span className="placeholder">Your speech will appear here live...</span>}
        </div>
      </div>

      <div className="card">
        <h2>Transcription History</h2>
        <div className="row">
          <input value={manual} onChange={(e) => setManual(e.target.value)} placeholder="Add a transcription manually" />
          <button className="btn small" onClick={addManual}>Add</button>
        </div>
        {items.length === 0 && <p className="placeholder">No transcriptions yet.</p>}
        <ul className="list">
          {items.map((it) => (
            <li key={it.id}>
              <small>
                {new Date(it.created_at).toLocaleString()}
                {it.updated_at !== it.created_at ? ' (edited)' : ''}
              </small>
              {editId === it.id ? (
                <>
                  <textarea value={editText} onChange={(e) => setEditText(e.target.value)} />
                  <div className="row">
                    <button className="btn small" onClick={() => saveEdit(it.id)}>Save</button>
                    <button className="btn small gray" onClick={() => setEditId(null)}>Cancel</button>
                  </div>
                </>
              ) : (
                <>
                  <p lang="hi">{it.text}</p>
                  <div className="row">
                    <button className="btn small" onClick={() => { setEditId(it.id); setEditText(it.text); }}>Edit</button>
                    <button className="btn small danger" onClick={() => remove(it.id)}>Delete</button>
                  </div>
                </>
              )}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
