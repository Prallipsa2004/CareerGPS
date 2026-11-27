import { useEffect, useState } from "react";
import { api } from "./api.js";
import { useAsync } from "./hooks.js";
import Start from "./Start.jsx";
import Profile from "./Profile.jsx";
import Dashboard from "./Dashboard.jsx";

const STAGES = [
  { id: "start", label: "Start" },
  { id: "profile", label: "Your skills" },
  { id: "results", label: "Results" },
];

function Rail({ stage, canProfile, onGo }) {
  const idx = STAGES.findIndex((s) => s.id === stage);
  return (
    <nav className="rail" aria-label="Progress">
      <ol>
        {STAGES.map((s, i) => {
          const enabled = i === 0 || canProfile;
          return (
            <li key={s.id} className={i < idx ? "past" : i === idx ? "here" : ""}>
              <button type="button" disabled={!enabled} aria-current={i === idx ? "step" : undefined} onClick={() => onGo(s.id)}>
                <span className="station" aria-hidden="true" />{s.label}
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

export default function App() {
  const [stage, setStage] = useState("start");
  const [state, setState] = useState({ target: null, current: null, entries: {}, limits: {}, resumeInfo: null });
  const meta = useAsync(() => api.meta(), "meta");
  const feats = useAsync(() => api.features(), "features");
  const [jobs, setJobs] = useState(null);
  useEffect(() => { api.map().then((m) => setJobs(m.jobs), () => setJobs(null)); }, []);
  useEffect(() => { window.scrollTo(0, 0); }, [stage]);

  const ready = feats.data && !feats.error;
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="top">
        <a className="brand" href="/" aria-label="CareerGPS home">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true"><path d="M5 24 L13 12 L19 18 L27 7" /><circle cx="27" cy="7" r="3.2" /></svg>
          CareerGPS
        </a>
        <Rail stage={stage} canProfile={Object.keys(state.entries).length > 0} onGo={setStage} />
      </header>
      <div id="main">
        {feats.error && <p className="error banner" role="alert">{feats.error.message}</p>}
        {stage === "start" && <Start jobs={jobs} state={state} setState={setState} onReady={() => setStage("profile")} />}
        {stage === "profile" && (ready ? <Profile state={state} setState={setState} features={feats.data.features} onDone={() => setStage("results")} /> : <p className="muted pad">Loading…</p>)}
        {stage === "results" && <Dashboard state={state} setState={setState} jobs={jobs} onEdit={() => setStage("profile")} />}
      </div>
      <footer className="foot">
        <p>
          CareerGPS compares your skills with O*NET occupation profiles. It is a planning aid, not career, legal or hiring advice, and
          nothing here predicts whether you'll get a job. Effort numbers are modelling estimates.
        </p>
        <p>{meta.data?.attribution}</p>
      </footer>
    </>
  );
}
