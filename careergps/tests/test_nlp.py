import json
from pathlib import Path

import pytest

from careergps.assess.quiz import Quiz
from careergps.nlp.resume import ResumeInferer, seniority_alpha
from careergps.nlp.roles import RoleModel, flatten

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inferer(store, synth_dir):
    texts = json.loads((synth_dir / "texts.json").read_text())
    syn = json.loads((ROOT / "data" / "synonyms.json").read_text())
    return ResumeInferer(store, texts, syn)


def test_seniority_cues():
    assert seniority_alpha("Final-year student, intern at a startup") == 0.55
    assert seniority_alpha("I have 2 years of experience") == 0.70
    assert seniority_alpha("6 years building services") == 0.80
    assert seniority_alpha("12 years in the industry") == 0.90
    assert seniority_alpha("Senior engineer") >= 0.85
    assert seniority_alpha("Experienced professional") == 0.65


def test_tools_found_with_source_and_levels(inferer, store):
    text = "Worked with Python, Git and Docker. Python scripts, Python tests, and more Python. Used SQL daily."
    out = inferer.infer(text)
    p = out["profile"]
    i = store.feat_idx["tool:Python"]
    assert p.source[i] == "resume-tool" and p.level[i] == pytest.approx(0.8)
    assert p.level[store.feat_idx["tool:Git"]] == pytest.approx(0.5)
    assert p.source[store.feat_idx["tool:Structured query language SQL"]] == "resume-tool"


def test_lowercase_prose_word_is_not_a_tool(inferer, store):
    out = inferer.infer("I like to git up early and python is a snake I saw once, nothing professional here at all.")
    assert out["profile"].source[store.feat_idx["tool:Git"]] != "resume-tool"


def test_two_character_names_are_ignored(store, synth_dir):
    store.tools["Go"] = {"cats": [], "hot": True, "demand": True, "jobs": 1}
    try:
        texts = json.loads((synth_dir / "texts.json").read_text())
        ri = ResumeInferer(store, texts, {})
        assert "Go" not in ri.find_tools("Time to Go and do some work. Go!")
    finally:
        store.tools.pop("Go", None)


def test_unassessed_stays_unassessed_without_evidence(inferer):
    out = inferer.infer("zzzz qqqq xxxx wwww vvvv uuuu tttt ssss rrrr")
    assert out["evidence"]["tools"] == 0 and out["evidence"]["role_inferred"] == 0


def test_role_model_recovers_training_titles(synth_dir):
    texts = json.loads((synth_dir / "texts.json").read_text())
    m = RoleModel.train(texts)
    xs, ys = flatten(texts)
    correct = sum(m.top_k(x, 1)[0][0] == y for x, y in zip(xs, ys))
    assert correct / len(xs) > 0.95
    assert m.top_k("job 7 worker", 1)[0][0] == "00-0007.00"
    assert m.top_k("jbo 7 wroker", 3)[0][0] == "00-0007.00"


def test_flatten_removes_duplicates_across_jobs():
    xs, ys = flatten({"a": ["Nurse", "nurse "], "b": ["NURSE", "Doctor"]})
    assert xs.count("nurse") == 1 and len(xs) == 2


def test_quiz_scoring_and_privacy():
    q = Quiz(ROOT / "data" / "quiz.json")
    for a in q.public():
        assert len(a["questions"]) == 3 and all("answer" not in x for x in a["questions"])
    answers = {qq["id"]: qq["answer"] for a in q.areas for qq in a["questions"]}
    assert all(r["level"] == pytest.approx(1.0) for r in q.score(answers))
    wrong = {k: (v + 1) % 4 for k, v in answers.items()}
    assert all(r["level"] == 0.0 for r in q.score(wrong))
    first = q.areas[0]["questions"][0]
    assert q.score({first["id"]: first["answer"]})[0]["level"] == 0.0
    with pytest.raises(ValueError):
        q.score({"nope": 0})
    with pytest.raises(ValueError):
        q.score({first["id"]: 9})


def test_quiz_bank_is_well_formed():
    q = Quiz(ROOT / "data" / "quiz.json")
    for a in q.areas:
        assert [x["difficulty"] for x in a["questions"]] == ["easy", "medium", "hard"]
        for x in a["questions"]:
            assert len(x["options"]) == 4 and 0 <= x["answer"] < 4 and len(set(x["options"])) == 4
