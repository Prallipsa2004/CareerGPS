import { useMemo, useState } from "react";
import { api } from "./api.js";
import { useAsync, useDebounced } from "./hooks.js";
import { Curve, JobMap, MatchBar } from "./charts.jsx";
import { CONFIDENCE, KIND_LABEL, effort, lvl, pct } from "./format.js";

const TABS = [
  { id: "overview", label: "Where you stand", needsTarget: true },
  { id: "plan", label: "What to learn first", needsTarget: true },
  { id: "route", label: "Route", needsTarget: true },
  { id: "pivot", label: "Jobs that fit you", needsTarget: false },
];

function Status({ s, children }) {
  if (s.loading) return <p className="muted busy" role="status">Working it out…</p>;
  if (s.error) return <p className="error" role="alert">{s.error.message}</p>;
  return children(s.data);
}

function Confidence({ label }) {
  const c = CONFIDENCE[label];
  return <span className={`conf conf-${label}`} title={c.hint}><span className="shape" aria-hidden="true" /> {c.text}</span>;
}

function Overview({ a, onPlan }) {
  const lowAssess = a.assessed_share < 0.6;
  return (
    <>
      <section className="readout">
        <div>
          <p className="big">{pct(a.match)}</p>
          <p className="big-label">match with {a.job.title}</p>
        </div>
        <div className="readout-detail">
          <MatchBar low={a.match_low} point={a.match} high={a.match_high} />
          <p>Likely between <strong>{pct(a.match_low)}</strong> and <strong>{pct(a.match_high)}</strong> once the uncertainty in your ratings and in the job data is counted.</p>
          <p className="muted">You've rated {pct(a.assessed_share)} of what this job asks for.</p>
        </div>
      </section>
      {lowAssess && (
        <p className="notice" role="note">
          Most skills here are unrated, so this estimate is wide. Rate more skills or take the quiz to narrow it.
        </p>
      )}

      <section>
        <h2>By type of skill</h2>
        <ul className="kinds">
          {Object.entries(a.by_kind).map(([k, v]) => (
            <li key={k}>
              <span>{KIND_LABEL[k] ?? v.label}</span>
              <MatchBar low={v.match} point={v.match} high={v.match} height={10} plain />
              <span className="num">{pct(v.match)}</span>
            </li>
          ))}
        </ul>
        <p className="hint">Software and tools count for at most a fifth of a job's requirements, so a long list of unfamiliar tools can't dominate.</p>
      </section>

      <section>
        <div className="head-row">
          <h2>Biggest gaps you can close</h2>
          <button className="ghost" type="button" onClick={onPlan}>See the learning plan</button>
        </div>
        {a.gaps.length === 0 ? <p>No trainable gaps. You meet this job's requirements on every skill we could compare.</p> : (
          <table>
            <thead><tr><th scope="col">Skill</th><th scope="col">You</th><th scope="col">Job needs</th><th scope="col">Chance it's real</th><th scope="col">Confidence</th></tr></thead>
            <tbody>
              {a.gaps.slice(0, 12).map((g) => (
                <tr key={g.key}>
                  <th scope="row">{g.name}<span className="sub">{KIND_LABEL[g.kind]}</span></th>
                  <td>{lvl(g.you)}</td><td>{lvl(g.required)}</td><td>{pct(g.p_gap)}</td><td><Confidence label={g.label} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="hint">{a.counts.confirmed} confirmed, {a.counts.likely} likely, {a.counts.uncertain} uncertain, {a.counts.unassessed} not rated.</p>
      </section>

      {a.fit_factors.length > 0 && (
        <section>
          <h2>Abilities this job leans on</h2>
          <p className="hint">Abilities are mostly fixed, so we don't put them in a learning plan. They decide how well the job fits you.</p>
          <ul className="plain">
            {a.fit_factors.slice(0, 6).map((g) => <li key={g.key}><strong>{g.name}</strong>: you {lvl(g.you)}, job {lvl(g.required)} <Confidence label={g.label} /></li>)}
          </ul>
        </section>
      )}
      {a.strengths.length > 0 && (
        <section>
          <h2>Where you already exceed the job</h2>
          <ul className="chips">{a.strengths.slice(0, 10).map((s) => <li key={s.key}>{s.name}</li>)}</ul>
        </section>
      )}
    </>
  );
}

function mergeSteps(steps) {
  const out = new Map();
  for (const s of steps) {
    const m = out.get(s.key);
    if (!m) out.set(s.key, { ...s, also_helps: [...s.also_helps] });
    else {
      m.to_level = s.to_level; m.effort += s.effort; m.gain_target += s.gain_target;
      for (const h of s.also_helps) if (!m.also_helps.some((x) => x.code === h.code)) m.also_helps.push(h);
    }
  }
  return [...out.values()];
}

function Plan({ body, onPick }) {
  const [breadth, setBreadth] = useState(0.35);
  const [steps, setSteps] = useState(12);
  const settledBreadth = useDebounced(breadth, 400);
  const settledSteps = useDebounced(steps, 400);
  const key = `${JSON.stringify(body)}|${settledBreadth}|${settledSteps}`;
  const s = useAsync(() => api.plan({ ...body, breadth: settledBreadth, steps: settledSteps }), key);
  return (
    <>
      <div className="controls">
        <div className="field inline"><label className="label" htmlFor="breadth">Focus</label>
          <span className="muted">only this job</span>
          <input id="breadth" type="range" min="0" max="1" step="0.05" value={breadth} onChange={(e) => setBreadth(Number(e.target.value))} />
          <span className="muted">keep options open</span></div>
        <div className="field inline"><label className="label" htmlFor="steps">Learning moves</label>
          <input id="steps" type="number" min="1" max="25" value={steps} onChange={(e) => setSteps(Math.max(1, Math.min(25, Number(e.target.value) || 1)))} /></div>
      </div>
      <Status s={s}>{(p) => (
        <>
          <section className="readout compact">
            <div><p className="big">{pct(p.match_before)} → {pct(p.match_after)}</p><p className="big-label">after {mergeSteps(p.steps).length} skills, {effort(p.total_effort)} effort points</p></div>
            <div className="readout-detail">
              <Curve points={p.curve} />
              <p className="hint">One effort point is roughly one level of progress on an essential skill. Hard-to-learn skills cost more.</p>
            </div>
          </section>
          {p.unlocked.count > 0 && (
            <p className="notice" role="note">
              This plan also gets you to 80% or more for <strong>{p.unlocked.count}</strong> other jobs
              {p.unlocked.examples.length ? `, such as ${p.unlocked.examples.slice(0, 3).map((e) => e.title).join(", ")}` : ""}.
              {breadth === 0 && " Raise the focus slider to favour skills that open more doors."}
            </p>
          )}
          <ol className="steps">
            {mergeSteps(p.steps).map((st) => (
              <li key={st.key}>
                <div className="step-head">
                  <h3>{st.name}</h3>
                  <span className="muted">{KIND_LABEL[st.kind]}</span>
                </div>
                <p className="step-meta">Level {lvl(st.from_level)} to {lvl(st.to_level)}. Effort {effort(st.effort)}. Adds {(st.gain_target * 100).toFixed(1)} points to your match.</p>
                {st.also_helps.length > 0 && <p className="hint">Also helps for {st.also_helps.map((h) => h.title).join(", ")}.</p>}
                <details>
                  <summary>Where to learn it</summary>
                  <ul className="plain">
                    {st.resources.map((r) => (
                      <li key={r.title}>{r.url ? <a href={r.url} target="_blank" rel="noreferrer noopener">{r.title}</a> : r.title}
                        <span className="muted"> {r.type}, {r.provider}, {r.level}</span></li>
                    ))}
                    {st.search.map((r) => <li key={r.url}><a href={r.url} target="_blank" rel="noreferrer noopener">{r.label}</a></li>)}
                  </ul>
                </details>
              </li>
            ))}
          </ol>
          {p.steps.length === 0 && <p>You already meet every trainable requirement for this job.</p>}
          <button className="ghost" type="button" onClick={onPick}>Compare with a stepping-stone route</button>
        </>
      )}</Status>
    </>
  );
}

function Route({ body, jobs, target }) {
  const s = useAsync(() => api.route({ ...body, alternatives: 2 }), JSON.stringify(body));
  const [which, setWhich] = useState(0);
  return (
    <Status s={s}>{(r) => {
      const options = [{ name: "Best route", ...r.best }, ...r.alternatives.map((a, i) => ({ name: `Alternative ${i + 1}`, ...a }))];
      const cur = options[Math.min(which, options.length - 1)];
      const saving = r.saving_vs_direct;
      const routes = options.map((o, i) => ({ hops: o.hops, active: i === which }));
      return (
        <>
          <section className="readout compact">
            <div>
              <p className="big">{saving >= 0.02 ? `${pct(saving)} cheaper` : "Go direct"}</p>
              <p className="big-label">{saving >= 0.02
                ? `than going straight to ${r.target.title}`
                : `No stepping stone beats the direct route to ${r.target.title}`}</p>
            </div>
            <p className="readout-detail">Direct effort {effort(r.direct_cost)}. This route {effort(cur.total_cost)}, with {cur.stops} stepping {cur.stops === 1 ? "stone" : "stones"}.
              Each hop includes a fixed cost for changing job, so tiny hops don't look free.</p>
          </section>
          {jobs && <JobMap jobs={jobs} routes={routes} start={r.start_xy} targetCode={target.code} />}
          <div className="segmented tabs-alt" role="radiogroup" aria-label="Route options">
            {options.map((o, i) => (
              <label key={o.name} className={i === which ? "on" : ""}>
                <input type="radio" name="route" checked={i === which} onChange={() => setWhich(i)} />{o.name} ({effort(o.total_cost)})
              </label>
            ))}
          </div>
          <ol className="hops">
            {cur.hops.map((h, i) => (
              <li key={h.code}>
                <h3>{i === cur.hops.length - 1 ? `Goal: ${h.title}` : `Stop ${i + 1}: ${h.title}`}</h3>
                <p className="step-meta">You'd be {pct(h.readiness_at_start)} ready at the start of this leg. Effort {effort(h.cost)}.</p>
                {h.skills_to_add.length > 0 && (
                  <ul className="chips">{h.skills_to_add.map((k) => <li key={k.key}>{k.name} {lvl(k.from_level)} to {lvl(k.to_level)}</li>)}</ul>
                )}
              </li>
            ))}
          </ol>
        </>
      );
    }}</Status>
  );
}

function Pivot({ body, onTarget }) {
  const s = useAsync(() => api.pivot(body), JSON.stringify(body));
  return (
    <Status s={s}>{(p) => (
      <>
        <p className="lede">{p.results.length} jobs that fit your strengths best, out of {p.allowed_jobs} we considered. Fit rewards jobs you could start soon and that lean on what you're strongest at compared with most people.</p>
        <ol className="pivots">
          {p.results.map((r) => (
            <li key={r.code}>
              <div className="step-head"><h3>{r.title}</h3>
                <button type="button" className="ghost small" onClick={() => onTarget({ code: r.code, title: r.title })}>Make this my target</button></div>
              <div className="trio">
                <div><span className="muted">Fit</span><MatchBar low={r.fit} point={r.fit} high={r.fit} height={10} plain /><span className="num">{pct(r.fit)}</span></div>
                <div><span className="muted">Ready now</span><MatchBar low={r.match} point={r.match} high={r.match} height={10} plain /><span className="num">{pct(r.match)}</span></div>
                <div><span className="muted">Matches your strengths</span><MatchBar low={r.alignment} point={r.alignment} high={r.alignment} height={10} plain /><span className="num">{pct(r.alignment)}</span></div>
              </div>
              <p className="hint">{r.description}</p>
              {r.strengths.length > 0 && <p><strong>Your edge:</strong> {r.strengths.map((x) => x.name).join(", ")}.</p>}
              {r.top_gaps.length > 0 && <p><strong>To learn:</strong> {r.top_gaps.map((x) => `${x.name} (${lvl(x.you)} to ${lvl(x.required)})`).join(", ")}.</p>}
              {r.fit_factors.length > 0 && <p className="muted">Fit depends on: {r.fit_factors.map((x) => x.name).join(", ")}.</p>}
            </li>
          ))}
        </ol>
      </>
    )}</Status>
  );
}

export default function Dashboard({ state, jobs, setState, onEdit }) {
  const { target, current, entries, limits } = state;
  const tabs = TABS.filter((t) => target || !t.needsTarget);
  const [tab, setTab] = useState(target ? "overview" : "pivot");
  const profile = useMemo(() => ({ entries }), [entries]);
  const constraints = useMemo(() => (Object.keys(limits).length ? { limits } : null), [limits]);
  const body = useMemo(() => ({ profile, target: target?.code, constraints }), [profile, target, constraints]);
  const analysis = useAsync(() => api.analyze(body), JSON.stringify(body), !!target && tab === "overview");
  const pivotBody = useMemo(() => ({ profile, current: current?.code ?? null, constraints, limit: 15 }), [profile, current, constraints]);
  const active = tabs.some((t) => t.id === tab) ? tab : tabs[0].id;

  return (
    <main className="dash">
      <header className="page-head">
        <h1>{target ? target.title : "Jobs that could fit you"}</h1>
        <div className="row">
          <button type="button" className="ghost small" onClick={onEdit}>Edit my skills</button>
          {target && <button type="button" className="ghost small" onClick={() => { setState((s) => ({ ...s, target: null })); setTab("pivot"); }}>Clear target</button>}
        </div>
      </header>
      <div className="tabs" role="tablist">
        {tabs.map((t) => (
          <button key={t.id} role="tab" type="button" id={`tab-${t.id}`} aria-selected={active === t.id} aria-controls="panel"
            tabIndex={active === t.id ? 0 : -1} onClick={() => setTab(t.id)}
            onKeyDown={(e) => {
              const i = tabs.findIndex((x) => x.id === active);
              if (e.key === "ArrowRight") setTab(tabs[(i + 1) % tabs.length].id);
              if (e.key === "ArrowLeft") setTab(tabs[(i - 1 + tabs.length) % tabs.length].id);
            }}>{t.label}</button>
        ))}
      </div>
      <div id="panel" role="tabpanel" aria-labelledby={`tab-${active}`}>
        {active === "overview" && <Status s={analysis}>{(a) => <Overview a={a} onPlan={() => setTab("plan")} />}</Status>}
        {active === "plan" && <Plan body={body} onPick={() => setTab("route")} />}
        {active === "route" && <Route body={body} jobs={jobs} target={target} />}
        {active === "pivot" && <Pivot body={pivotBody} onTarget={(t) => { setState((s) => ({ ...s, target: t })); setTab("overview"); }} />}
      </div>
    </main>
  );
}
