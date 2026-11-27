import { useEffect, useId, useState } from "react";
import { api } from "./api.js";
import { useDebounced } from "./hooks.js";

export default function RoleSearch({ label, hint, value, onChange, optional = false }) {
  const id = useId();
  const [q, setQ] = useState("");
  const [results, setResults] = useState([]);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const dq = useDebounced(q.trim());

  useEffect(() => {
    if (dq.length < 2) { setResults([]); return undefined; }
    let live = true;
    setBusy(true);
    api.searchRoles(dq).then(
      (r) => { if (live) { setResults(r.results); setError(null); setBusy(false); } },
      (e) => { if (live) { setError(e.message); setBusy(false); } },
    );
    return () => { live = false; };
  }, [dq]);

  if (value) {
    return (
      <div className="field">
        <span className="label">{label}</span>
        <div className="chosen">
          <strong>{value.title}</strong>
          <button type="button" className="link" onClick={() => onChange(null)}>Change</button>
        </div>
      </div>
    );
  }
  return (
    <div className="field">
      <label className="label" htmlFor={id}>{label}{optional && <span className="opt"> (optional)</span>}</label>
      {hint && <p className="hint" id={`${id}-h`}>{hint}</p>}
      <input id={id} type="search" autoComplete="off" value={q} placeholder="Try “data scientist” or “nurse”"
        aria-describedby={hint ? `${id}-h` : undefined} aria-expanded={open && results.length > 0} aria-controls={`${id}-l`}
        onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)} />
      {error && <p className="error" role="alert">{error}</p>}
      {open && dq.length >= 2 && (
        <ul className="options" id={`${id}-l`}>
          {busy && !results.length && <li className="muted">Searching…</li>}
          {!busy && !results.length && !error && <li className="muted">No match. Try a broader title.</li>}
          {results.map((r) => (
            <li key={r.code}>
              <button type="button" onClick={() => { onChange({ code: r.code, title: r.title }); setQ(""); setOpen(false); }}>
                {r.title}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
