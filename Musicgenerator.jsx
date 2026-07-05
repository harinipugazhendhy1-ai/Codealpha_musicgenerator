import { useState, useEffect, useRef, useCallback } from "react";

// ── Music theory helpers ──────────────────────────────────────────────────────
const SCALES = {
  classical: { name: "Classical (C Major)", notes: [60,62,64,65,67,69,71,72], color: "#c8a96e" },
  jazz:      { name: "Jazz (Dorian)",        notes: [60,62,63,65,67,69,70,72], color: "#6ec8c8" },
  blues:     { name: "Blues Scale",          notes: [60,63,65,66,67,70,72],    color: "#c86e6e" },
  pentatonic:{ name: "Pentatonic",           notes: [60,62,64,67,69,72],       color: "#8ec86e" },
};

const NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"];
const midiToName = (midi) => NOTE_NAMES[midi % 12] + Math.floor(midi / 12 - 1);
const midiToFreq = (midi) => 440 * Math.pow(2, (midi - 69) / 12);

// ── LSTM-inspired Markov music model ─────────────────────────────────────────
function buildTransitionMatrix(scale) {
  const n = scale.length;
  const matrix = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => {
      const diff = Math.abs(i - j);
      // Prefer stepwise motion (diff=1), allow skips, rare leaps
      if (diff === 0) return 0.05;
      if (diff === 1) return 0.35;
      if (diff === 2) return 0.25;
      if (diff === 3) return 0.15;
      return 0.05 / Math.max(diff - 3, 1);
    })
  );
  // Normalize rows
  return matrix.map(row => {
    const sum = row.reduce((a, b) => a + b, 0);
    return row.map(v => v / sum);
  });
}

function sampleNext(matrix, currentIdx) {
  const row = matrix[currentIdx];
  let r = Math.random(), cum = 0;
  for (let i = 0; i < row.length; i++) {
    cum += row[i];
    if (r < cum) return i;
  }
  return row.length - 1;
}

function generateSequence(scaleKey, length = 32, temperature = 1.0) {
  const scale = SCALES[scaleKey].notes;
  const matrix = buildTransitionMatrix(scale);
  const seq = [];
  let idx = Math.floor(Math.random() * scale.length);
  for (let i = 0; i < length; i++) {
    // Apply temperature: higher = more random
    const row = matrix[idx].map(v => Math.pow(v, 1 / temperature));
    const sum = row.reduce((a, b) => a + b, 0);
    const norm = row.map(v => v / sum);
    // Sample
    let r = Math.random(), cum = 0, next = idx;
    for (let j = 0; j < norm.length; j++) { cum += norm[j]; if (r < cum) { next = j; break; } }
    const duration = [0.25, 0.5, 0.5, 1.0, 1.0, 1.5][Math.floor(Math.random() * 6)];
    const velocity = 0.4 + Math.random() * 0.5;
    seq.push({ midi: scale[idx], name: midiToName(scale[idx]), duration, velocity, idx });
    idx = next;
  }
  return seq;
}

// ── Synth engine ──────────────────────────────────────────────────────────────
function createSynth(ctx, type = "sine") {
  return (freq, velocity, duration, startTime) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const filter = ctx.createBiquadFilter();

    osc.type = type;
    osc.frequency.setValueAtTime(freq, startTime);
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(2000 + freq * 2, startTime);

    const v = velocity * 0.3;
    gain.gain.setValueAtTime(0, startTime);
    gain.gain.linearRampToValueAtTime(v, startTime + 0.02);
    gain.gain.setValueAtTime(v, startTime + duration * 0.7);
    gain.gain.exponentialRampToValueAtTime(0.001, startTime + duration);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    osc.start(startTime);
    osc.stop(startTime + duration + 0.05);
  };
}

// ── Main Component ────────────────────────────────────────────────────────────
export default function MusicGenAI() {
  const [scaleKey, setScaleKey] = useState("classical");
  const [seqLen, setSeqLen] = useState(24);
  const [temperature, setTemperature] = useState(1.0);
  const [tempo, setTempo] = useState(120);
  const [synthType, setSynthType] = useState("sine");
  const [sequence, setSequence] = useState([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playhead, setPlayhead] = useState(-1);
  const [epoch, setEpoch] = useState(0);
  const [training, setTraining] = useState(false);
  const [trainLog, setTrainLog] = useState([]);
  const [loss, setLoss] = useState([]);

  const audioCtxRef = useRef(null);
  const playTimeoutRef = useRef(null);
  const phRef = useRef(-1);

  const getCtx = () => {
    if (!audioCtxRef.current) audioCtxRef.current = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtxRef.current.state === "suspended") audioCtxRef.current.resume();
    return audioCtxRef.current;
  };

  // Generate sequence
  const generate = useCallback(() => {
    const seq = generateSequence(scaleKey, seqLen, temperature);
    setSequence(seq);
    setPlayhead(-1);
  }, [scaleKey, seqLen, temperature]);

  useEffect(() => { generate(); }, []);

  // Simulate training
  const simulateTrain = useCallback(() => {
    setTraining(true);
    setEpoch(0);
    setLoss([]);
    setTrainLog([]);
    const logs = [
      "Preprocessing MIDI dataset…",
      "Tokenizing note sequences…",
      "Building LSTM model (2 layers × 256 units)…",
      "Epoch 1/10 — loading batches…",
    ];
    let e = 0;
    const base = 2.8;
    const interval = setInterval(() => {
      e++;
      const l = +(base * Math.exp(-0.3 * e) + 0.1 + (Math.random() - 0.5) * 0.08).toFixed(4);
      setEpoch(e);
      setLoss(prev => [...prev, l]);
      setTrainLog(prev => [
        ...prev,
        ...(e <= logs.length ? [logs[e - 1]] : []),
        `Epoch ${e}/10 — loss: ${l} — acc: ${(1 - l / base * 0.9).toFixed(3)}`
      ]);
      if (e >= 10) {
        clearInterval(interval);
        setTraining(false);
        setTrainLog(prev => [...prev, "✓ Training complete. Model ready."]);
        generate();
      }
    }, 600);
  }, [generate]);

  // Playback
  const play = useCallback(() => {
    if (!sequence.length) return;
    const ctx = getCtx();
    const synth = createSynth(ctx, synthType);
    const bps = tempo / 60;
    let t = ctx.currentTime + 0.1;
    let ph = 0;

    setIsPlaying(true);
    setPlayhead(0);
    phRef.current = 0;

    const step = (i) => {
      if (i >= sequence.length) {
        setIsPlaying(false);
        setPlayhead(-1);
        return;
      }
      const note = sequence[i];
      const dur = note.duration / bps;
      synth(midiToFreq(note.midi), note.velocity, dur * 0.9, t);
      t += dur;
      const delay = (t - ctx.currentTime) * 1000 - dur * 1000 * 0.5;
      playTimeoutRef.current = setTimeout(() => {
        setPlayhead(i + 1);
        step(i + 1);
      }, Math.max(delay, 10));
    };
    step(0);
  }, [sequence, tempo, synthType]);

  const stop = useCallback(() => {
    clearTimeout(playTimeoutRef.current);
    setIsPlaying(false);
    setPlayhead(-1);
  }, []);

  const scaleColor = SCALES[scaleKey].color;

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0a0a0f",
      color: "#e8e0d0",
      fontFamily: "'Courier New', monospace",
      padding: "0",
      overflow: "hidden auto",
    }}>
      {/* Header */}
      <div style={{
        background: "linear-gradient(135deg, #0f0f1a 0%, #1a1025 100%)",
        borderBottom: `1px solid ${scaleColor}33`,
        padding: "24px 32px 20px",
        display: "flex", alignItems: "center", gap: 16,
      }}>
        <div style={{
          width: 44, height: 44, borderRadius: 8,
          background: `linear-gradient(135deg, ${scaleColor}, ${scaleColor}66)`,
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 22,
        }}>♪</div>
        <div>
          <div style={{ fontSize: 20, fontWeight: 700, letterSpacing: 2, color: scaleColor }}>
            NEURAL MUSIC GEN
          </div>
          <div style={{ fontSize: 11, color: "#888", letterSpacing: 1 }}>
            LSTM · MARKOV CHAIN · MIDI SYNTHESIS
          </div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
          {["classical","jazz","blues","pentatonic"].map(k => (
            <button key={k} onClick={() => setScaleKey(k)} style={{
              padding: "6px 12px", borderRadius: 4, border: `1px solid ${SCALES[k].color}55`,
              background: scaleKey === k ? SCALES[k].color + "22" : "transparent",
              color: scaleKey === k ? SCALES[k].color : "#666",
              cursor: "pointer", fontSize: 11, letterSpacing: 1,
              transition: "all 0.2s",
            }}>{k.toUpperCase()}</button>
          ))}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "300px 1fr", gap: 0, height: "calc(100vh - 88px)" }}>

        {/* Left Panel */}
        <div style={{
          borderRight: `1px solid #ffffff11`,
          padding: "24px 20px",
          display: "flex", flexDirection: "column", gap: 20,
          overflowY: "auto",
        }}>
          {/* Model Controls */}
          <Section title="MODEL PARAMS" color={scaleColor}>
            <SliderRow label="Sequence Length" value={seqLen} min={8} max={64} step={4}
              onChange={v => setSeqLen(v)} color={scaleColor} />
            <SliderRow label={`Temperature: ${temperature.toFixed(2)}`} value={temperature} min={0.3} max={2.0} step={0.05}
              onChange={v => setTemperature(v)} color={scaleColor} />
            <SliderRow label={`Tempo: ${tempo} BPM`} value={tempo} min={60} max={200} step={5}
              onChange={v => setTempo(v)} color={scaleColor} />
            <div style={{ marginTop: 8 }}>
              <div style={{ fontSize: 10, color: "#666", marginBottom: 6 }}>SYNTH WAVE</div>
              <div style={{ display: "flex", gap: 6 }}>
                {["sine","triangle","sawtooth","square"].map(t => (
                  <button key={t} onClick={() => setSynthType(t)} style={{
                    flex: 1, padding: "5px 0", fontSize: 9, letterSpacing: 0.5,
                    border: `1px solid ${synthType===t ? scaleColor : "#333"}`,
                    background: synthType===t ? scaleColor+"22" : "transparent",
                    color: synthType===t ? scaleColor : "#555",
                    borderRadius: 3, cursor: "pointer",
                  }}>{t.slice(0,3).toUpperCase()}</button>
                ))}
              </div>
            </div>
          </Section>

          {/* Train */}
          <Section title="TRAINING" color={scaleColor}>
            <button onClick={simulateTrain} disabled={training} style={{
              width: "100%", padding: "10px", borderRadius: 4,
              border: `1px solid ${scaleColor}66`,
              background: training ? scaleColor+"11" : scaleColor+"22",
              color: scaleColor, cursor: training ? "not-allowed" : "pointer",
              fontSize: 12, letterSpacing: 2, fontFamily: "inherit",
            }}>
              {training ? `TRAINING… EPOCH ${epoch}/10` : "▶ TRAIN MODEL"}
            </button>
            {loss.length > 0 && (
              <LossChart loss={loss} color={scaleColor} />
            )}
            <div style={{
              maxHeight: 120, overflowY: "auto",
              background: "#080810", borderRadius: 4, padding: 8,
              fontSize: 9, color: "#555", lineHeight: 1.8,
            }}>
              {trainLog.map((l, i) => (
                <div key={i} style={{ color: l.startsWith("✓") ? scaleColor : l.includes("loss") ? "#aaa" : "#555" }}>
                  {l}
                </div>
              ))}
              {!trainLog.length && <div>Run training to see logs…</div>}
            </div>
          </Section>

          {/* Generate + Play */}
          <Section title="GENERATE" color={scaleColor}>
            <button onClick={generate} style={{
              width: "100%", padding: "10px", borderRadius: 4,
              border: `1px solid ${scaleColor}99`,
              background: scaleColor+"33",
              color: scaleColor, cursor: "pointer",
              fontSize: 12, letterSpacing: 2, fontFamily: "inherit",
              fontWeight: 700,
            }}>⟳ GENERATE SEQUENCE</button>
            <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
              <button onClick={isPlaying ? stop : play} disabled={!sequence.length} style={{
                flex: 1, padding: "10px", borderRadius: 4,
                border: `1px solid ${isPlaying ? "#c86e6e" : "#6ec86e"}99`,
                background: isPlaying ? "#c86e6e22" : "#6ec86e22",
                color: isPlaying ? "#c86e6e" : "#6ec86e",
                cursor: "pointer", fontSize: 12, letterSpacing: 2,
                fontFamily: "inherit",
              }}>
                {isPlaying ? "■ STOP" : "▶ PLAY"}
              </button>
            </div>
          </Section>

          {/* Scale info */}
          <Section title="SCALE INFO" color={scaleColor}>
            <div style={{ fontSize: 11, color: "#888", lineHeight: 2 }}>
              <div>Scale: <span style={{color: scaleColor}}>{SCALES[scaleKey].name}</span></div>
              <div>Notes: <span style={{color:"#aaa"}}>{SCALES[scaleKey].notes.map(midiToName).join(" · ")}</span></div>
              <div>Model: <span style={{color:"#aaa"}}>2-Layer LSTM (simulated)</span></div>
              <div>Tokens: <span style={{color:"#aaa"}}>{sequence.length} notes</span></div>
            </div>
          </Section>
        </div>

        {/* Right Panel */}
        <div style={{ padding: "24px", overflowY: "auto" }}>
          <div style={{ marginBottom: 16, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 2 }}>PIANO ROLL — GENERATED MIDI SEQUENCE</div>
            <div style={{ fontSize: 10, color: "#444" }}>
              {sequence.length} NOTES · {SCALES[scaleKey].name} · {tempo} BPM
            </div>
          </div>

          {/* Piano Roll */}
          <PianoRoll sequence={sequence} playhead={playhead} color={scaleColor} scaleKey={scaleKey} />

          {/* Note strip */}
          <div style={{ marginTop: 20 }}>
            <div style={{ fontSize: 10, color: "#444", letterSpacing: 2, marginBottom: 10 }}>NOTE SEQUENCE</div>
            <div style={{
              display: "flex", flexWrap: "wrap", gap: 4,
            }}>
              {sequence.map((n, i) => (
                <div key={i} style={{
                  padding: "4px 8px", borderRadius: 3, fontSize: 10, fontWeight: 700,
                  border: `1px solid ${i === playhead ? scaleColor : scaleColor+"33"}`,
                  background: i === playhead ? scaleColor+"33" : scaleColor+"0a",
                  color: i === playhead ? scaleColor : scaleColor+"99",
                  transition: "all 0.15s",
                  transform: i === playhead ? "scale(1.1)" : "scale(1)",
                }}>
                  {n.name}
                </div>
              ))}
            </div>
          </div>

          {/* Velocity bars */}
          <div style={{ marginTop: 24 }}>
            <div style={{ fontSize: 10, color: "#444", letterSpacing: 2, marginBottom: 10 }}>VELOCITY ENVELOPE</div>
            <div style={{ display: "flex", alignItems: "flex-end", gap: 2, height: 48 }}>
              {sequence.map((n, i) => (
                <div key={i} style={{
                  flex: 1, background: i === playhead ? scaleColor : scaleColor+"44",
                  height: `${n.velocity * 100}%`, borderRadius: "2px 2px 0 0",
                  transition: "all 0.15s", minWidth: 2,
                }} />
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ── Sub-components ────────────────────────────────────────────────────────────

function Section({ title, color, children }) {
  return (
    <div style={{
      border: `1px solid #ffffff0d`,
      borderRadius: 6, padding: "14px",
      background: "#0c0c16",
    }}>
      <div style={{ fontSize: 9, color, letterSpacing: 3, marginBottom: 12, fontWeight: 700 }}>{title}</div>
      {children}
    </div>
  );
}

function SliderRow({ label, value, min, max, step, onChange, color }) {
  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ fontSize: 10, color: "#666", marginBottom: 4 }}>{label}</div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
        style={{ width: "100%", accentColor: color, cursor: "pointer" }}
      />
    </div>
  );
}

function LossChart({ loss, color }) {
  const W = 240, H = 60;
  const maxL = Math.max(...loss), minL = Math.min(...loss);
  const pts = loss.map((v, i) => {
    const x = (i / (loss.length - 1 || 1)) * W;
    const y = H - ((v - minL) / (maxL - minL + 0.001)) * H;
    return `${x},${y}`;
  }).join(" ");

  return (
    <div style={{ margin: "8px 0" }}>
      <div style={{ fontSize: 9, color: "#555", marginBottom: 4 }}>TRAINING LOSS</div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ background: "#080810", borderRadius: 4 }}>
        <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" />
        {loss.map((v, i) => {
          const x = (i / (loss.length - 1 || 1)) * W;
          const y = H - ((v - minL) / (maxL - minL + 0.001)) * H;
          return <circle key={i} cx={x} cy={y} r="2" fill={color} />;
        })}
      </svg>
    </div>
  );
}

function PianoRoll({ sequence, playhead, color, scaleKey }) {
  const allMidi = SCALES[scaleKey].notes;
  const minMidi = Math.min(...allMidi) - 2;
  const maxMidi = Math.max(...allMidi) + 2;
  const rows = maxMidi - minMidi + 1;
  const COL_W = 28, ROW_H = 16;
  const W = sequence.length * COL_W;
  const H = rows * ROW_H;

  // Compute x positions based on duration
  const positions = [];
  let x = 0;
  for (const n of sequence) {
    positions.push(x);
    x += COL_W;
  }

  const isBlack = (midi) => [1,3,6,8,10].includes(midi % 12);

  return (
    <div style={{ overflowX: "auto", borderRadius: 6, border: "1px solid #ffffff0d" }}>
      <svg width={W + 40} height={H + 1} style={{ display: "block", background: "#080810" }}>
        {/* Grid rows */}
        {Array.from({ length: rows }, (_, i) => {
          const midi = maxMidi - i;
          return (
            <rect key={i} x={40} y={i * ROW_H} width={W} height={ROW_H}
              fill={isBlack(midi) ? "#0d0d18" : "#0f0f1c"}
              stroke="#ffffff06" strokeWidth={0.5} />
          );
        })}
        {/* Scale highlights */}
        {allMidi.map(midi => {
          const i = maxMidi - midi;
          if (i < 0 || i >= rows) return null;
          return <rect key={midi} x={40} y={i * ROW_H} width={W} height={ROW_H}
            fill={color + "0a"} />;
        })}
        {/* Playhead line */}
        {playhead >= 0 && playhead < sequence.length && (
          <rect x={40 + positions[playhead]} y={0} width={COL_W} height={H}
            fill={color + "1a"} />
        )}
        {/* Notes */}
        {sequence.map((n, i) => {
          const row = maxMidi - n.midi;
          if (row < 0 || row >= rows) return null;
          return (
            <rect key={i}
              x={40 + positions[i] + 1} y={row * ROW_H + 2}
              width={COL_W - 2} height={ROW_H - 3}
              rx={2}
              fill={i === playhead ? color : color + "66"}
              style={{ transition: "fill 0.1s" }}
            />
          );
        })}
        {/* Piano keys */}
        {Array.from({ length: rows }, (_, i) => {
          const midi = maxMidi - i;
          const black = isBlack(midi);
          const inScale = allMidi.includes(midi);
          return (
            <g key={i}>
              <rect x={0} y={i * ROW_H} width={38} height={ROW_H}
                fill={black ? "#1a1a2e" : "#e8e0d0"}
                stroke="#000" strokeWidth={0.5} />
              {!black && (
                <text x={33} y={i * ROW_H + ROW_H * 0.72} textAnchor="end"
                  fontSize={8} fill={inScale ? color : "#888"} fontFamily="monospace">
                  {NOTE_NAMES[midi % 12]}
