export class ApiError extends Error {
  constructor(message, code, status) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`/api${path}`, options);
  } catch {
    throw new ApiError("Can't reach the CareerGPS server. Check your connection and try again.", "network", 0);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : "Something went wrong on the server.";
    throw new ApiError(detail, body?.code ?? "error", res.status);
  }
  return body;
}

const post = (path, data) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

export const api = {
  meta: () => request("/meta"),
  features: () => request("/features"),
  map: () => request("/map"),
  searchRoles: (q) => request(`/roles/search?q=${encodeURIComponent(q)}`),
  role: (code) => request(`/roles/${encodeURIComponent(code)}`),
  quiz: () => request("/quiz"),
  scoreQuiz: (answers) => post("/quiz/score", { answers }),
  fromResume: (text) => post("/profile/from-resume", { text }),
  fromResumeFile: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/profile/from-resume-file", { method: "POST", body: form });
  },
  fromJob: (code) => post("/profile/from-job", { code }),
  analyze: (body) => post("/analyze", body),
  plan: (body) => post("/plan", body),
  route: (body) => post("/route", body),
  pivot: (body) => post("/pivot", body),
};
