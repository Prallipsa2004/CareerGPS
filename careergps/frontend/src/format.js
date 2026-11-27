export const pct = (x) => `${Math.round(x * 100)}%`;
export const lvl = (x) => (x * 7).toFixed(1);
export const effort = (x) => x.toFixed(1);

export const KIND_LABEL = {
  essential: "Essential skills",
  transfer: "Transferable skills",
  knowledge: "Knowledge",
  tool: "Software and tools",
  ability: "Abilities",
};

export const SOURCE_LABEL = {
  manual: "set by you",
  quiz: "from quiz",
  "resume-tool": "tool in resume",
  "resume-keyword": "keyword in resume",
  "resume-role": "guessed from resume role",
  "job-profile": "typical for that job",
};

export const CONFIDENCE = {
  confirmed: { text: "Confirmed gap", shape: "●", hint: "Very likely a real gap" },
  likely: { text: "Likely gap", shape: "◐", hint: "Probably a real gap" },
  uncertain: { text: "Uncertain", shape: "○", hint: "Could be noise in the data or your rating" },
  unassessed: { text: "Not rated", shape: "◌", hint: "You haven't rated this yet" },
};

export const GROUPS = [
  { id: "cognitive", label: "Thinking and mental demands" },
  { id: "psychomotor", label: "Hand-eye coordination and dexterity" },
  { id: "physical", label: "Physical strength and stamina" },
  { id: "sensory", label: "Vision, hearing and other senses" },
];
