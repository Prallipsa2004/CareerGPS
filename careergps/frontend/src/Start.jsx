import { useRef, useState } from "react";
import { api } from "./api.js";
import RoleSearch from "./RoleSearch.jsx";
import { JobMap } from "./charts.jsx";

const METHODS = [
  { id: "resume", label: "Resume" },
  { id: "job", label: "Current job" },
  { id: "blank", label: "From scratch" },
];

export default function Start({ jobs, state, setState, onReady }) {
  const [method, setMethod] = useState("resume");
  const [text, setText] = useState("");
  const [current, setCurrent] = useState(state.current);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const fileRef = useRef(null);
  const target = state.target;

  const canGo = method === "resume" ? text.trim().length >= 20 : method === "job" ? !!current : true;

  async function go(file) {
    setBusy(true); setError(null);
    try {
      let res = { entries: {} };
      let info = null;
      if (file) res = await api.fromResumeFile(file);
      else if (method === "resume") res = await api.fromResume(text);
      else if (method === "job") res = await api.fromJob(current.code);
      if (res.top_roles) info = { roles: res.top_roles, evidence: res.evidence };
      setState((s) => ({ ...s, current: method === "job" ? current : s.current, entries: res.entries, resumeInfo: info }));
      onReady();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="start">
      <section className="start-main">
        <h1>Find the shortest route to the job you want.</h1>
        <p className="lede">
          Tell us where you are and where you're heading. CareerGPS shows which skills you're missing, which ones to learn
          first, and whether a stepping-stone job makes the trip cheaper.
        </p>

        <RoleSearch label="The job you want" value={target} onChange={(t) => setState((s) => ({ ...s, target: t }))}
          hint="Not sure yet? Leave this empty and we'll suggest jobs that fit you." optional />

        <fieldset className="methods">
          <legend className="label">Where are you now?</legend>
          <div className="segmented" role="radiogroup">
            {METHODS.map((m) => (
              <label key={m.id} className={method === m.id ? "on" : ""}>
                <input type="radio" name="method" value={m.id} checked={method === m.id} onChange={() => setMethod(m.id)} />
                {m.label}
              </label>
            ))}
          </div>
        </fieldset>

        {method === "resume" && (
          <div className="field">
            <label className="label" htmlFor="resume">Resume text</label>
            <textarea id="resume" rows={7} value={text} onChange={(e) => setText(e.target.value)}
              placeholder="Paste your resume here. It's analysed on the server, never stored or logged." />
            <div className="row">
              <input ref={fileRef} type="file" accept=".pdf,.txt,.md" hidden onChange={(e) => e.target.files[0] && go(e.target.files[0])} />
              <button type="button" className="ghost" disabled={busy} onClick={() => fileRef.current.click()}>Upload a PDF or text file</button>
              <span className="hint">Up to 3 MB. Scanned images aren't supported.</span>
            </div>
          </div>
        )}
        {method === "job" && (
          <RoleSearch label="Your current or most recent job" value={current} onChange={setCurrent}
            hint="We'll start from what people in that job typically know, then you adjust." />
        )}
        {method === "blank" && <p className="hint">You'll rate each skill yourself on the next screen. Skills you skip count as “not rated”, and results say so.</p>}

        {error && <p className="error" role="alert">{error}</p>}
        <button type="button" className="primary" disabled={!canGo || busy} onClick={() => go()}>
          {busy ? "Reading…" : "Review my skills"}
        </button>
      </section>
      <aside className="start-map" aria-hidden={jobs ? undefined : true}>
        {jobs ? <JobMap jobs={jobs} targetCode={target?.code} startCode={method === "job" ? current?.code : null} ambient />
          : <div className="map-skeleton" />}
        <p className="map-note">910 jobs. Closer dots need more similar skills.</p>
      </aside>
    </main>
  );
}
