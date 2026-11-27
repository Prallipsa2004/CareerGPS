import { useMemo, useState } from "react";
import { api } from "./api.js";
import { useAsync } from "./hooks.js";
import { GROUPS, KIND_LABEL, SOURCE_LABEL, lvl } from "./format.js";

const TOOL_LEVELS = [
  { id: "never", label: "Haven't used", level: 0 },
  { id: "used", label: "Used it", level: 0.45 },
  { id: "comfortable", label: "Comfortable", level: 0.85 },
];
const toolChoice = (l) => (l == null ? null : l < 0.2 ? "never" : l < 0.65 ? "used" : "comfortable");

function Source({ entry }) {
  if (!entry) return <span className="badge none">not rated</span>;
  return <span className={`badge src-${entry.source}`}>{SOURCE_LABEL[entry.source]}</span>;
}

function SkillRow({ f, entry, onSet, onClear }) {
  const id = `s-${f.key}`;
  return (
    <div className={`skill${entry ? "" : " unrated"}`}>
      <label htmlFor={id}>{f.name}</label>
      <input id={id} type="range" min="0" max="7" step="0.5" value={entry ? entry.level * 7 : 0}
        aria-valuetext={entry ? `${lvl(entry.level)} out of 7` : "not rated"}
        onChange={(e) => onSet(f.key, Number(e.target.value) / 7)} />
      <output>{entry ? lvl(entry.level) : "–"}</output>
      <Source entry={entry} />
      {entry && <button type="button" className="link small" onClick={() => onClear(f.key)}>Clear</button>}
    </div>
  );
}

function ToolRow({ f, entry, onSet, onClear }) {
  const cur = toolChoice(entry?.level);
  return (
    <div className="skill tool">
      <span id={`t-${f.key}`}>{f.name}</span>
      <div className="segmented small" role="radiogroup" aria-labelledby={`t-${f.key}`}>
        {TOOL_LEVELS.map((t) => (
          <label key={t.id} className={cur === t.id ? "on" : ""}>
            <input type="radio" name={`t-${f.key}`} checked={cur === t.id} onChange={() => onSet(f.key, t.level)} />
            {t.label}
          </label>
        ))}
      </div>
      <Source entry={entry} />
      {entry && <button type="button" className="link small" onClick={() => onClear(f.key)}>Clear</button>}
    </div>
  );
}

function Quiz({ onScored }) {
  const quiz = useAsync(() => api.quiz(), "quiz");
  const [answers, setAnswers] = useState({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  if (quiz.loading) return <p className="muted">Loading quiz…</p>;
  if (quiz.error) return <p className="error" role="alert">{quiz.error.message}</p>;
  const total = quiz.data.areas.reduce((n, a) => n + a.questions.length, 0);
  const done = Object.keys(answers).length;
  async function submit() {
    setBusy(true); setError(null);
    try { onScored(await api.scoreQuiz(answers)); setAnswers({}); } catch (e) { setError(e.message); } finally { setBusy(false); }
  }
  return (
    <div className="quiz">
      {quiz.data.areas.map((a) => (
        <fieldset key={a.id}>
          <legend>{a.label}</legend>
          {a.questions.map((q) => (
            <div key={q.id} className="q">
              <p>{q.text}</p>
              <div className="opts">
                {q.options.map((o, i) => (
                  <label key={i}><input type="radio" name={q.id} checked={answers[q.id] === i} onChange={() => setAnswers((s) => ({ ...s, [q.id]: i }))} />{o}</label>
                ))}
              </div>
            </div>
          ))}
        </fieldset>
      ))}
      {error && <p className="error" role="alert">{error}</p>}
      <button type="button" className="primary" disabled={!done || busy} onClick={submit}>
        {busy ? "Scoring…" : `Score my answers (${done} of ${total} answered)`}
      </button>
      <p className="hint">Unanswered areas are left as they were. Scores correct for lucky guesses.</p>
    </div>
  );
}

function Limits({ limits, setLimits }) {
  return (
    <div className="limits">
      <p className="hint">
        Use this only if something rules a type of work out for you. Jobs that depend heavily on a capped area are left out of
        suggestions. A job you pick as your target is never hidden.
      </p>
      {GROUPS.map((g) => {
        const on = limits[g.id] != null;
        return (
          <div key={g.id} className="limit">
            <label className="check"><input type="checkbox" checked={on} onChange={(e) => setLimits((l) => {
              const n = { ...l }; if (e.target.checked) n[g.id] = 0.5; else delete n[g.id]; return n;
            })} />{g.label}</label>
            {on && (
              <div className="skill">
                <label htmlFor={`lim-${g.id}`}>Highest demand I can meet</label>
                <input id={`lim-${g.id}`} type="range" min="0" max="7" step="0.5" value={limits[g.id] * 7}
                  onChange={(e) => setLimits((l) => ({ ...l, [g.id]: Number(e.target.value) / 7 }))} />
                <output>{lvl(limits[g.id])}</output>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export default function Profile({ state, setState, features, onDone }) {
  const { entries, limits, target, resumeInfo } = state;
  const [toolQ, setToolQ] = useState("");
  const role = useAsync(() => api.role(target.code), target?.code, !!target);

  const byKey = useMemo(() => Object.fromEntries(features.map((f) => [f.key, f])), [features]);
  const set = (key, level) => setState((s) => ({ ...s, entries: { ...s.entries, [key]: { level, source: "manual" } } }));
  const clear = (key) => setState((s) => { const e = { ...s.entries }; delete e[key]; return { ...s, entries: e }; });
  const setLimits = (fn) => setState((s) => ({ ...s, limits: typeof fn === "function" ? fn(s.limits) : fn }));
  const merge = (res) => setState((s) => ({ ...s, entries: { ...s.entries, ...res.entries } }));

  const keyNeeds = (role.data?.requirements ?? []).filter((r) => r.kind !== "ability").slice(0, 14).map((r) => byKey[r.key]).filter(Boolean);
  const levelFeatures = features.filter((f) => f.kind !== "tool" && f.kind !== "ability");
  const visible = ([k, e]) => !k.startsWith("tool:") || e.level > 0;
  const rated = Object.entries(entries).filter(visible).length;
  const toolHits = toolQ.trim().length >= 2
    ? features.filter((f) => f.kind === "tool" && f.name.toLowerCase().includes(toolQ.trim().toLowerCase())).slice(0, 8) : [];
  const ratedTools = Object.entries(entries).filter(([k, e]) => k.startsWith("tool:") && e.level > 0).map(([k]) => byKey[k]).filter(Boolean).slice(0, 40);
  const row = (f) => f.kind === "tool"
    ? <ToolRow key={f.key} f={f} entry={entries[f.key]} onSet={set} onClear={clear} />
    : <SkillRow key={f.key} f={f} entry={entries[f.key]} onSet={set} onClear={clear} />;

  return (
    <main className="profile">
      <header className="page-head">
        <h1>Check what we found</h1>
        <p className="lede">
          {rated ? `${rated} skills rated so far.` : "Nothing rated yet."} Adjust anything that looks wrong. Skills we only guessed
          carry more uncertainty, and the results show that.
        </p>
        {resumeInfo && (
          <p className="hint">
            Closest roles to your resume: {resumeInfo.roles.slice(0, 3).map((r) => r.title).join(", ")}. Levels are 0 to 7, as in O*NET.
          </p>
        )}
      </header>

      {target && (
        <section>
          <h2>Matters most for {target.title}</h2>
          {role.loading ? <p className="muted">Loading…</p> : keyNeeds.map(row)}
        </section>
      )}

      <section>
        <h2>Software and tools</h2>
        <p className="hint">Add the tools you know. Tools count for at most a fifth of a job's requirements.</p>
        <div className="field inline">
          <label className="label" htmlFor="toolq">Find a tool</label>
          <input id="toolq" type="search" value={toolQ} onChange={(e) => setToolQ(e.target.value)} placeholder="Excel, Python, Tableau…" />
        </div>
        {toolHits.map(row)}
        {!toolHits.length && toolQ.trim().length >= 2 && <p className="muted">No tool by that name.</p>}
        {ratedTools.length > 0 && <><h3>Your tools</h3>{ratedTools.map(row)}</>}
      </section>

      {["essential", "transfer", "knowledge"].map((kind) => (
        <details key={kind}>
          <summary><h2>{KIND_LABEL[kind]}</h2><span className="muted">{levelFeatures.filter((f) => f.kind === kind).length} skills</span></summary>
          {levelFeatures.filter((f) => f.kind === kind).map(row)}
        </details>
      ))}

      <details>
        <summary><h2>Take a short quiz</h2><span className="muted">24 questions, 8 areas</span></summary>
        <Quiz onScored={merge} />
      </details>
      <details>
        <summary><h2>Limits on the kind of work</h2><span className="muted">optional</span></summary>
        <Limits limits={limits} setLimits={setLimits} />
      </details>

      <div className="sticky-actions">
        <button type="button" className="primary" onClick={onDone}>{target ? "See my results" : "Suggest jobs for me"}</button>
      </div>
    </main>
  );
}
